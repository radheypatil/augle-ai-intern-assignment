"""Custom PyTorch CNN detector, manual training loop, and TensorBoard tracking.

Defines a custom Residual-SE-FPN object detector built strictly from scratch
(no pre-built ResNet or off-the-shelf backbone), a custom GIoU + Focal +
Label-Smoothed Cross-Entropy loss, manual backpropagation with gradient
clipping, CosineAnnealingLR scheduling, Early Stopping, and TensorBoard logging
of scalar curves and annotated augmented sample images at every epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dataset import create_dataloaders, denormalize_image


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))
        return x * scale


class ResidualMultiKernelBlock(nn.Module):
    """Custom residual block fusing 3x3 local and 3x3 dilated (5x5 RF) branches."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        half_ch = max(16, out_channels // 2)

        self.branch_local = nn.Sequential(
            nn.Conv2d(
                in_channels, half_ch, kernel_size=3, stride=stride, padding=1, bias=False
            ),
            nn.BatchNorm2d(half_ch),
            nn.SiLU(inplace=True),
        )
        self.branch_context = nn.Sequential(
            nn.Conv2d(
                in_channels,
                half_ch,
                kernel_size=3,
                stride=stride,
                padding=2,
                dilation=2,
                bias=False,
            ),
            nn.BatchNorm2d(half_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(half_ch * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.se = SEBlock(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.branch_local(x), self.branch_context(x)], dim=1)
        feat = self.se(self.fuse(feat))
        return self.out_act(feat + self.shortcut(x))


class DetectionHead(nn.Module):
    """Shared anchor-free multi-scale detection head."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.cls_tower = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.reg_tower = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.obj_pred = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.cls_pred = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.box_pred = nn.Conv2d(in_channels, 4, kernel_size=1)

        nn.init.constant_(self.obj_pred.bias, -2.19)  # prior prob ~0.10

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_feat = self.cls_tower(x)
        reg_feat = self.reg_tower(x)
        return {
            "obj": self.obj_pred(cls_feat),
            "cls": self.cls_pred(cls_feat),
            "box": self.box_pred(reg_feat),
        }


class PCBResidualFPNDetector(nn.Module):
    """Custom multi-scale Residual-SE-FPN CNN detector built from scratch."""

    def __init__(self, num_classes: int, fpn_channels: int = 96) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fpn_channels = fpn_channels

        # Stem: H -> H/4
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )

        # 3-stage custom residual backbone: strides 8, 16, 32
        self.stage1 = nn.Sequential(
            ResidualMultiKernelBlock(64, 96, stride=2),
            ResidualMultiKernelBlock(96, 96, stride=1),
        )
        self.stage2 = nn.Sequential(
            ResidualMultiKernelBlock(96, 160, stride=2),
            ResidualMultiKernelBlock(160, 160, stride=1),
        )
        self.stage3 = nn.Sequential(
            ResidualMultiKernelBlock(160, 256, stride=2),
            ResidualMultiKernelBlock(256, 256, stride=1),
        )

        # FPN lateral projections
        self.lat3 = nn.Sequential(
            nn.Conv2d(96, fpn_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
        )
        self.lat4 = nn.Sequential(
            nn.Conv2d(160, fpn_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
        )
        self.lat5 = nn.Sequential(
            nn.Conv2d(256, fpn_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
        )

        # FPN smoothing convolutions
        self.smooth3 = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.SiLU(inplace=True),
        )
        self.smooth4 = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.SiLU(inplace=True),
        )
        self.smooth5 = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels),
            nn.SiLU(inplace=True),
        )

        self.head = DetectionHead(fpn_channels, num_classes)

    def forward(self, x: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        x = self.stem(x)
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)

        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")

        p3 = self.smooth3(p3)
        p4 = self.smooth4(p4)
        p5 = self.smooth5(p5)

        return [self.head(p3), self.head(p4), self.head(p5)]


def decode_grid_boxes(
    raw_box: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode raw [B, 4, H, W] predictions to normalized [B, H, W, 4] xyxy and xywh."""
    _, _, h_grid, w_grid = raw_box.shape
    device = raw_box.device
    dtype = raw_box.dtype

    gy = torch.arange(h_grid, device=device, dtype=dtype).view(1, h_grid, 1)
    gx = torch.arange(w_grid, device=device, dtype=dtype).view(1, 1, w_grid)

    raw_permuted = raw_box.permute(0, 2, 3, 1)
    cx = (gx + torch.sigmoid(raw_permuted[..., 0])) / float(w_grid)
    cy = (gy + torch.sigmoid(raw_permuted[..., 1])) / float(h_grid)
    bw = torch.clamp(torch.sigmoid(raw_permuted[..., 2]), min=1e-4, max=1.0)
    bh = torch.clamp(torch.sigmoid(raw_permuted[..., 3]), min=1e-4, max=1.0)

    x1 = torch.clamp(cx - 0.5 * bw, 0.0, 1.0)
    y1 = torch.clamp(cy - 0.5 * bh, 0.0, 1.0)
    x2 = torch.clamp(cx + 0.5 * bw, 0.0, 1.0)
    y2 = torch.clamp(cy + 0.5 * bh, 0.0, 1.0)

    xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
    xywh = torch.stack([cx, cy, bw, bh], dim=-1)
    return xyxy, xywh


def compute_giou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute vectorized Generalized IoU (GIoU) loss for [N, 4] normalized boxes."""
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0.0) * torch.clamp(
        inter_y2 - inter_y1, min=0.0
    )

    pred_area = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    tgt_area = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    union_area = torch.clamp(pred_area + tgt_area - inter_area, min=1e-7)
    iou = inter_area / union_area

    enc_x1 = torch.minimum(px1, tx1)
    enc_y1 = torch.minimum(py1, ty1)
    enc_x2 = torch.maximum(px2, tx2)
    enc_y2 = torch.maximum(py2, ty2)
    enc_area = torch.clamp(enc_x2 - enc_x1, min=0.0) * torch.clamp(
        enc_y2 - enc_y1, min=0.0
    )
    enc_area = torch.clamp(enc_area, min=1e-7)

    giou = iou - (enc_area - union_area) / enc_area
    return (1.0 - giou).mean()


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute balanced focal loss on objectness logits."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    alpha_factor = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    modulating = (1.0 - pt).pow(gamma)
    loss = alpha_factor * modulating * bce
    num_pos = torch.clamp(targets.sum(), min=1.0)
    return loss.sum() / num_pos


class PCBDetectionLoss(nn.Module):
    """Custom multi-scale loss combining GIoU, L1, Focal Objectness, and CrossEntropy."""

    def __init__(
        self,
        num_classes: int,
        image_size: Tuple[int, int],
        box_weight: float = 5.0,
        obj_weight: float = 1.0,
        cls_weight: float = 1.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.box_weight = box_weight
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight

    @staticmethod
    def _select_fpn_level(max_side_px: float) -> int:
        if max_side_px < 72.0:
            return 0  # P3 (stride 8)
        if max_side_px < 176.0:
            return 1  # P4 (stride 16)
        return 2  # P5 (stride 32)

    def forward(
        self,
        preds: List[Dict[str, torch.Tensor]],
        targets: Sequence[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        img_h, img_w = self.image_size
        device = preds[0]["obj"].device
        batch_size = preds[0]["obj"].shape[0]

        obj_targets = [
            torch.zeros_like(level["obj"]) for level in preds
        ]

        pos_pred_xyxy: List[torch.Tensor] = []
        pos_pred_xywh: List[torch.Tensor] = []
        pos_tgt_xyxy: List[torch.Tensor] = []
        pos_tgt_xywh: List[torch.Tensor] = []
        pos_cls_logits: List[torch.Tensor] = []
        pos_cls_targets: List[torch.Tensor] = []

        decoded_levels = [decode_grid_boxes(level["box"]) for level in preds]

        for b_idx in range(batch_size):
            gt_boxes = targets[b_idx]["boxes"].to(device)
            gt_labels = targets[b_idx]["labels"].to(device)
            if gt_boxes.numel() == 0:
                continue

            for obj_idx in range(gt_boxes.shape[0]):
                x1, y1, x2, y2 = gt_boxes[obj_idx]
                bw_px = float((x2 - x1).item())
                bh_px = float((y2 - y1).item())
                if bw_px <= 1.0 or bh_px <= 1.0:
                    continue

                lvl_idx = self._select_fpn_level(max(bw_px, bh_px))
                _, _, h_grid, w_grid = preds[lvl_idx]["obj"].shape

                nx1 = torch.clamp(x1 / float(img_w), 0.0, 1.0)
                ny1 = torch.clamp(y1 / float(img_h), 0.0, 1.0)
                nx2 = torch.clamp(x2 / float(img_w), 0.0, 1.0)
                ny2 = torch.clamp(y2 / float(img_h), 0.0, 1.0)

                cx = 0.5 * (nx1 + nx2)
                cy = 0.5 * (ny1 + ny2)
                nw = torch.clamp(nx2 - nx1, min=1e-4, max=1.0)
                nh = torch.clamp(ny2 - ny1, min=1e-4, max=1.0)

                gx = min(w_grid - 1, max(0, int(cx.item() * w_grid)))
                gy = min(h_grid - 1, max(0, int(cy.item() * h_grid)))

                obj_targets[lvl_idx][b_idx, 0, gy, gx] = 1.0

                pred_xyxy_lvl, pred_xywh_lvl = decoded_levels[lvl_idx]
                pos_pred_xyxy.append(pred_xyxy_lvl[b_idx, gy, gx])
                pos_pred_xywh.append(pred_xywh_lvl[b_idx, gy, gx])
                pos_tgt_xyxy.append(torch.stack([nx1, ny1, nx2, ny2]))
                pos_tgt_xywh.append(torch.stack([cx, cy, nw, nh]))
                pos_cls_logits.append(preds[lvl_idx]["cls"][b_idx, :, gy, gx])
                pos_cls_targets.append(gt_labels[obj_idx])

        obj_loss = torch.tensor(0.0, device=device)
        for lvl_idx, level in enumerate(preds):
            obj_loss = obj_loss + binary_focal_loss_with_logits(
                level["obj"], obj_targets[lvl_idx]
            )
        obj_loss = obj_loss / float(len(preds))

        if pos_pred_xyxy:
            p_xyxy = torch.stack(pos_pred_xyxy, dim=0)
            p_xywh = torch.stack(pos_pred_xywh, dim=0)
            t_xyxy = torch.stack(pos_tgt_xyxy, dim=0)
            t_xywh = torch.stack(pos_tgt_xywh, dim=0)
            p_cls = torch.stack(pos_cls_logits, dim=0)
            t_cls = torch.stack(pos_cls_targets, dim=0)

            giou = compute_giou_loss(p_xyxy, t_xyxy)
            l1 = F.smooth_l1_loss(p_xywh, t_xywh, beta=0.05)
            box_loss = giou + 0.5 * l1
            cls_loss = F.cross_entropy(p_cls, t_cls, label_smoothing=0.05)
        else:
            zero_anchor = sum(level["box"].sum() * 0.0 + level["cls"].sum() * 0.0 for level in preds)
            box_loss = zero_anchor
            cls_loss = zero_anchor

        total_loss = (
            self.box_weight * box_loss
            + self.obj_weight * obj_loss
            + self.cls_weight * cls_loss
        )
        breakdown = {
            "total": float(total_loss.item()),
            "box": float(box_loss.item()),
            "obj": float(obj_loss.item()),
            "cls": float(cls_loss.item()),
        }
        return total_loss, breakdown


class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = math.inf
        self.best_epoch = -1
        self.counter = 0
        self.should_stop = False

    def step(
        self,
        val_loss: float,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        improved = val_loss < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.checkpoint_path is not None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "meta": extra_meta or {},
                }
                torch.save(payload, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


def pure_pytorch_nms(
    boxes_xyxy: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.45,
) -> torch.Tensor:
    """Pure PyTorch Non-Maximum Suppression returning kept indices."""
    if boxes_xyxy.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes_xyxy.device)

    order = scores.argsort(descending=True)
    keep: List[int] = []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = torch.clamp(x2 - x1, min=0.0) * torch.clamp(y2 - y1, min=0.0)

    while order.numel() > 0:
        idx = int(order[0].item())
        keep.append(idx)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[idx], x1[rest])
        yy1 = torch.maximum(y1[idx], y1[rest])
        xx2 = torch.minimum(x2[idx], x2[rest])
        yy2 = torch.minimum(y2[idx], y2[rest])
        inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
        union = torch.clamp(areas[idx] + areas[rest] - inter, min=1e-7)
        iou = inter / union
        order = rest[iou <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes_xyxy.device)


def decode_predictions_for_image(
    preds: List[Dict[str, torch.Tensor]],
    batch_idx: int,
    image_size: Tuple[int, int],
    conf_threshold: float = 0.25,
    nms_iou: float = 0.45,
    max_detections: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode multi-scale predictions for one image into pixel boxes, labels, and scores."""
    img_h, img_w = image_size
    all_boxes: List[torch.Tensor] = []
    all_scores: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for level in preds:
        xyxy_norm, _ = decode_grid_boxes(level["box"][batch_idx : batch_idx + 1])
        obj_probs = torch.sigmoid(level["obj"][batch_idx, 0])  # [H, W]
        cls_probs = torch.softmax(level["cls"][batch_idx], dim=0)  # [C, H, W]
        best_cls_prob, best_cls_idx = cls_probs.max(dim=0)
        combined_score = obj_probs * best_cls_prob

        mask = combined_score >= conf_threshold
        if not mask.any():
            continue

        boxes = xyxy_norm[0][mask].clone()
        boxes[:, [0, 2]] *= float(img_w)
        boxes[:, [1, 3]] *= float(img_h)
        all_boxes.append(boxes)
        all_scores.append(combined_score[mask])
        all_labels.append(best_cls_idx[mask])

    if not all_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    cat_boxes = torch.cat(all_boxes, dim=0)
    cat_scores = torch.cat(all_scores, dim=0)
    cat_labels = torch.cat(all_labels, dim=0)

    keep = pure_pytorch_nms(cat_boxes, cat_scores, iou_threshold=nms_iou)[:max_detections]
    return (
        cat_boxes[keep].detach().cpu().numpy(),
        cat_labels[keep].detach().cpu().numpy(),
        cat_scores[keep].detach().cpu().numpy(),
    )


def compute_pairwise_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute [M, N] pairwise IoU matrix between two [xyxy] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    xa1, ya1, xa2, ya2 = np.split(boxes_a, 4, axis=1)
    xb1, yb1, xb2, yb2 = np.split(boxes_b, 4, axis=1)

    ix1 = np.maximum(xa1, xb1.T)
    iy1 = np.maximum(ya1, yb1.T)
    ix2 = np.minimum(xa2, xb2.T)
    iy2 = np.minimum(ya2, yb2.T)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_b = np.maximum(0.0, xb2 - xb1) * np.maximum(0.0, yb2 - yb1)
    union = np.maximum(1e-7, area_a + area_b.T - inter)
    return (inter / union).astype(np.float32)


def render_annotated_grid(
    images: torch.Tensor,
    targets: Sequence[Dict[str, Any]],
    preds: List[Dict[str, torch.Tensor]],
    idx_to_name: Dict[int, str],
    image_size: Tuple[int, int],
    max_samples: int = 4,
) -> torch.Tensor:
    """Render augmented/val sample images with GT (green) & predicted (red) boxes."""
    count = min(max_samples, images.shape[0])
    rendered: List[np.ndarray] = []

    for idx in range(count):
        rgb = denormalize_image(images[idx])
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        gt_boxes = targets[idx]["boxes"].cpu().numpy()
        gt_labels = targets[idx]["labels"].cpu().numpy()
        for box, lbl in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 210, 40), 2)
            name = idx_to_name.get(int(lbl), str(lbl))
            cv2.putText(
                canvas,
                f"GT:{name}",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (40, 210, 40),
                1,
                cv2.LINE_AA,
            )

        pred_boxes, pred_labels, pred_scores = decode_predictions_for_image(
            preds, batch_idx=idx, image_size=image_size, conf_threshold=0.15
        )
        for box, lbl, scr in zip(pred_boxes, pred_labels, pred_scores):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (30, 30, 230), 1)
            name = idx_to_name.get(int(lbl), str(lbl))
            cv2.putText(
                canvas,
                f"P:{name} {scr:.2f}",
                (x1, min(image_size[0] - 4, y2 + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (30, 30, 230),
                1,
                cv2.LINE_AA,
            )

        rendered.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    while len(rendered) < 4 and len(rendered) > 1:
        rendered.append(np.zeros_like(rendered[0]))

    if len(rendered) == 1:
        grid = rendered[0]
    else:
        top = np.concatenate(rendered[:2], axis=1)
        bot = np.concatenate(rendered[2:4], axis=1)
        grid = np.concatenate([top, bot], axis=0)

    return torch.from_numpy(grid.transpose(2, 0, 1)).to(torch.uint8)


@dataclass
class EpochMetrics:
    epoch: int
    train_total_loss: float
    train_box_loss: float
    train_obj_loss: float
    train_cls_loss: float
    val_total_loss: float
    val_box_loss: float
    val_obj_loss: float
    val_cls_loss: float
    val_mean_iou: float
    val_cls_acc: float
    val_precision_50: float
    val_recall_50: float
    learning_rate: float
    epoch_seconds: float
    is_best: bool


def evaluate_epoch(
    model: nn.Module,
    val_loader: Any,
    criterion: PCBDetectionLoss,
    device: torch.device,
    image_size: Tuple[int, int],
) -> Tuple[Dict[str, float], Optional[Tuple[torch.Tensor, Sequence[Dict[str, Any]], List[Dict[str, torch.Tensor]]]]]:
    """Run one validation epoch without gradients and compute detection metrics."""
    model.eval()
    totals = {"total": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0}
    num_batches = 0

    matched_ious: List[float] = []
    cls_correct = 0
    cls_total = 0
    tp_50 = 0
    fp_50 = 0
    fn_50 = 0
    sample_snapshot = None

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(val_loader):
            images = images.to(device)
            preds = model(images)
            _, breakdown = criterion(preds, targets)
            for key in totals:
                totals[key] += breakdown[key]
            num_batches += 1

            if batch_idx == 0:
                sample_snapshot = (
                    images.detach().cpu(),
                    targets,
                    [{k: v.detach().cpu() for k, v in lvl.items()} for lvl in preds],
                )

            for i in range(images.shape[0]):
                gt_boxes = targets[i]["boxes"].cpu().numpy()
                gt_labels = targets[i]["labels"].cpu().numpy()
                pred_boxes, pred_labels, _ = decode_predictions_for_image(
                    preds, batch_idx=i, image_size=image_size, conf_threshold=0.15
                )

                if len(gt_boxes) == 0:
                    fp_50 += len(pred_boxes)
                    continue
                if len(pred_boxes) == 0:
                    fn_50 += len(gt_boxes)
                    matched_ious.extend([0.0] * len(gt_boxes))
                    continue

                iou_mat = compute_pairwise_iou_np(gt_boxes, pred_boxes)
                best_pred_per_gt = iou_mat.argmax(axis=1)
                best_iou_per_gt = iou_mat.max(axis=1)
                matched_ious.extend(best_iou_per_gt.tolist())

                for g_idx, p_idx in enumerate(best_pred_per_gt):
                    cls_total += 1
                    if int(pred_labels[p_idx]) == int(gt_labels[g_idx]):
                        cls_correct += 1

                matched_gt = set()
                for p_idx in range(len(pred_boxes)):
                    g_best = int(iou_mat[:, p_idx].argmax())
                    if (
                        iou_mat[g_best, p_idx] >= 0.50
                        and int(pred_labels[p_idx]) == int(gt_labels[g_best])
                        and g_best not in matched_gt
                    ):
                        tp_50 += 1
                        matched_gt.add(g_best)
                    else:
                        fp_50 += 1
                fn_50 += max(0, len(gt_boxes) - len(matched_gt))

    denom = max(1, num_batches)
    precision = tp_50 / max(1, tp_50 + fp_50)
    recall = tp_50 / max(1, tp_50 + fn_50)
    metrics = {
        "total": totals["total"] / denom,
        "box": totals["box"] / denom,
        "obj": totals["obj"] / denom,
        "cls": totals["cls"] / denom,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "cls_acc": float(cls_correct / max(1, cls_total)),
        "precision_50": float(precision),
        "recall_50": float(recall),
    }
    return metrics, sample_snapshot


def train_model(args: argparse.Namespace) -> None:
    """Execute full manual PyTorch training loop with TensorBoard & log export."""
    set_reproducible_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    image_size = (args.img_size, args.img_size)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    tb_dir = output_dir / "tensorboard"
    metrics_log_path = output_dir / "training_metrics.log"
    summary_json_path = output_dir / "training_summary.json"

    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=args.annotations,
        images_dir=args.images_dir,
        image_size=image_size,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=0,
        seed=args.seed,
    )

    print(
        f"Device: {device} | Train images: {len(train_ds)} | Val images: {len(val_ds)} | "
        f"Classes ({train_ds.num_classes}): {train_ds.idx_to_cat_name}"
    )

    model = PCBResidualFPNDetector(
        num_classes=train_ds.num_classes,
        fpn_channels=args.fpn_channels,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Custom PCBResidualFPNDetector initialized with {total_params:,} parameters.")

    criterion = PCBDetectionLoss(
        num_classes=train_ds.num_classes,
        image_size=image_size,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )
    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=1e-4,
        checkpoint_path=ckpt_dir / "best_model.pt",
    )

    writer = SummaryWriter(log_dir=str(tb_dir))
    history: List[Dict[str, Any]] = []

    with metrics_log_path.open("w", encoding="utf-8") as log_fh:
        log_fh.write(
            json.dumps(
                {
                    "event": "training_start",
                    "device": str(device),
                    "model": "PCBResidualFPNDetector",
                    "num_parameters": total_params,
                    "num_classes": train_ds.num_classes,
                    "categories": train_ds.idx_to_cat_name,
                    "train_samples": len(train_ds),
                    "val_samples": len(val_ds),
                    "image_size": image_size,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "initial_lr": args.lr,
                    "seed": args.seed,
                }
            )
            + "\n"
        )

        stopped_early = False
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            train_totals = {"total": 0.0, "box": 0.0, "obj": 0.0, "cls": 0.0}
            train_batches = 0
            train_sample_snapshot = None

            for batch_idx, (images, targets) in enumerate(train_loader):
                images = images.to(device)
                optimizer.zero_grad(set_to_none=True)

                preds = model(images)
                loss, breakdown = criterion(preds, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                for key in train_totals:
                    train_totals[key] += breakdown[key]
                train_batches += 1

                if batch_idx == 0:
                    train_sample_snapshot = (
                        images.detach().cpu(),
                        targets,
                        [{k: v.detach().cpu() for k, v in lvl.items()} for lvl in preds],
                    )

            scheduler.step()
            current_lr = float(optimizer.param_groups[0]["lr"])

            denom = max(1, train_batches)
            train_avg = {k: v / denom for k, v in train_totals.items()}

            val_metrics, val_snapshot = evaluate_epoch(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                image_size=image_size,
            )

            is_best = early_stopping.step(
                val_loss=val_metrics["total"],
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                extra_meta={
                    "categories": train_ds.idx_to_cat_name,
                    "image_size": image_size,
                },
            )
            elapsed = time.perf_counter() - t0

            record = EpochMetrics(
                epoch=epoch,
                train_total_loss=train_avg["total"],
                train_box_loss=train_avg["box"],
                train_obj_loss=train_avg["obj"],
                train_cls_loss=train_avg["cls"],
                val_total_loss=val_metrics["total"],
                val_box_loss=val_metrics["box"],
                val_obj_loss=val_metrics["obj"],
                val_cls_loss=val_metrics["cls"],
                val_mean_iou=val_metrics["mean_iou"],
                val_cls_acc=val_metrics["cls_acc"],
                val_precision_50=val_metrics["precision_50"],
                val_recall_50=val_metrics["recall_50"],
                learning_rate=current_lr,
                epoch_seconds=elapsed,
                is_best=is_best,
            )
            rec_dict = {"event": "epoch_metrics", **record.__dict__}
            history.append(rec_dict)
            log_fh.write(json.dumps(rec_dict) + "\n")
            log_fh.flush()

            # TensorBoard scalar tracking
            writer.add_scalar("Loss/train_total", record.train_total_loss, epoch)
            writer.add_scalar("Loss/train_box", record.train_box_loss, epoch)
            writer.add_scalar("Loss/train_obj", record.train_obj_loss, epoch)
            writer.add_scalar("Loss/train_cls", record.train_cls_loss, epoch)
            writer.add_scalar("Loss/val_total", record.val_total_loss, epoch)
            writer.add_scalar("Loss/val_box", record.val_box_loss, epoch)
            writer.add_scalar("Loss/val_obj", record.val_obj_loss, epoch)
            writer.add_scalar("Loss/val_cls", record.val_cls_loss, epoch)
            writer.add_scalar("Metrics/val_mean_iou", record.val_mean_iou, epoch)
            writer.add_scalar("Metrics/val_cls_acc", record.val_cls_acc, epoch)
            writer.add_scalar("Metrics/val_precision_50", record.val_precision_50, epoch)
            writer.add_scalar("Metrics/val_recall_50", record.val_recall_50, epoch)
            writer.add_scalar("LR/learning_rate", record.learning_rate, epoch)

            # Log augmented training samples & validation samples at each epoch checkpoint
            if train_sample_snapshot is not None:
                aug_grid = render_annotated_grid(
                    images=train_sample_snapshot[0],
                    targets=train_sample_snapshot[1],
                    preds=train_sample_snapshot[2],
                    idx_to_name=train_ds.idx_to_cat_name,
                    image_size=image_size,
                )
                writer.add_image("Samples/train_augmented_epoch", aug_grid, epoch)

            if val_snapshot is not None:
                val_grid = render_annotated_grid(
                    images=val_snapshot[0],
                    targets=val_snapshot[1],
                    preds=val_snapshot[2],
                    idx_to_name=train_ds.idx_to_cat_name,
                    image_size=image_size,
                )
                writer.add_image("Samples/val_epoch_predictions", val_grid, epoch)

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={record.train_total_loss:.4f} | "
                f"val_loss={record.val_total_loss:.4f} | "
                f"val_iou={record.val_mean_iou:.3f} | "
                f"val_cls_acc={record.val_cls_acc:.3f} | "
                f"lr={record.learning_rate:.6f} | "
                f"best={'*' if is_best else '-'} ({elapsed:.1f}s)"
            )

            if early_stopping.should_stop:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best val_loss={early_stopping.best_loss:.4f} at epoch {early_stopping.best_epoch}."
                )
                break

        end_record = {
            "event": "training_end",
            "stopped_early": stopped_early,
            "best_epoch": early_stopping.best_epoch,
            "best_val_loss": early_stopping.best_loss,
            "checkpoint_path": str(ckpt_dir / "best_model.pt"),
        }
        log_fh.write(json.dumps(end_record) + "\n")

    writer.close()

    with summary_json_path.open("w", encoding="utf-8") as sum_fh:
        json.dump(
            {
                "model": "PCBResidualFPNDetector",
                "num_parameters": total_params,
                "best_epoch": early_stopping.best_epoch,
                "best_val_loss": early_stopping.best_loss,
                "stopped_early": stopped_early,
                "epochs_completed": len(history),
                "history": history,
            },
            sum_fh,
            indent=2,
        )
    print(f"Training complete. TensorBoard logs: {tb_dir} | Metrics log: {metrics_log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train custom PCBResidualFPNDetector from scratch on COCO annotations."
    )
    parser.add_argument("--annotations", type=str, default="data/annotations.json")
    parser.add_argument("--images-dir", type=str, default="data/images")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--fpn-channels", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train_model(parse_args())
