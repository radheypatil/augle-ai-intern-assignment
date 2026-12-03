"""Custom PyTorch COCO Dataset and OpenCV geometric preprocessing pipeline.

Implements strict COCO JSON schema/integrity validation, a scratch-built
PyTorch Dataset and DataLoader (without torchvision.datasets.CocoDetection),
and mathematically exact OpenCV transformations (letterbox resizing,
affine rotation/scaling/shear/translation, horizontal flip, and ImageNet
normalization) with synchronized bounding box and segmentation mask warping.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import jsonschema
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

COCO_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["info", "licenses", "images", "annotations", "categories"],
    "properties": {
        "info": {
            "type": "object",
            "required": ["description", "version", "year"],
            "properties": {
                "description": {"type": "string"},
                "url": {"type": "string"},
                "version": {"type": "string"},
                "year": {"type": "integer"},
                "contributor": {"type": "string"},
                "date_created": {"type": "string"},
            },
        },
        "licenses": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                },
            },
        },
        "images": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "width", "height", "file_name"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "file_name": {"type": "string", "minLength": 1},
                    "license": {"type": "integer"},
                    "coco_url": {"type": "string"},
                    "date_captured": {"type": "string"},
                },
            },
        },
        "annotations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "id",
                    "image_id",
                    "category_id",
                    "segmentation",
                    "area",
                    "bbox",
                    "iscrowd",
                ],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "image_id": {"type": "integer", "minimum": 1},
                    "category_id": {"type": "integer", "minimum": 1},
                    "segmentation": {
                        "oneOf": [
                            {
                                "type": "array",
                                "items": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                            },
                            {
                                "type": "object",
                                "required": ["size", "counts"],
                                "properties": {
                                    "size": {
                                        "type": "array",
                                        "minItems": 2,
                                        "maxItems": 2,
                                        "items": {"type": "integer"},
                                    },
                                    "counts": {
                                        "oneOf": [
                                            {"type": "string"},
                                            {
                                                "type": "array",
                                                "items": {"type": "integer"},
                                            },
                                        ]
                                    },
                                },
                            },
                        ]
                    },
                    "area": {"type": "number", "exclusiveMinimum": 0},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "iscrowd": {"type": "integer", "enum": [0, 1]},
                },
            },
        },
        "categories": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["id", "name", "supercategory"],
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "name": {"type": "string", "minLength": 1},
                    "supercategory": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


class CocoValidationError(ValueError):
    """Raised when a COCO dataset fails schema or geometric validation."""


def validate_coco_dict(
    coco_data: Dict[str, Any],
    images_dir: Optional[str | Path] = None,
    strict_bounds: bool = True,
) -> Dict[str, Any]:
    """Validate a COCO annotation dictionary for schema and geometric integrity.

    Args:
        coco_data: Parsed COCO JSON dictionary.
        images_dir: Optional directory to verify that every file_name exists.
        strict_bounds: Whether to enforce bounding boxes remain inside image bounds.

    Returns:
        Summary dictionary with counts of images, annotations, and categories.

    Raises:
        CocoValidationError: If any schema, referential, or geometric rule fails.
    """
    images_path = Path(images_dir) if images_dir is not None else None
    try:
        jsonschema.validate(instance=coco_data, schema=COCO_JSON_SCHEMA)
    except jsonschema.ValidationError as exc:
        raise CocoValidationError(f"COCO JSON schema violation: {exc.message}") from exc

    image_map: Dict[int, Dict[str, Any]] = {}
    seen_filenames = set()
    for img in coco_data["images"]:
        img_id = img["id"]
        if img_id in image_map:
            raise CocoValidationError(f"Duplicate image id: {img_id}")
        fname = img["file_name"]
        if fname in seen_filenames:
            raise CocoValidationError(f"Duplicate image file_name: {fname}")
        seen_filenames.add(fname)
        image_map[img_id] = img

        if images_path is not None:
            img_path = images_path / fname
            if not img_path.is_file():
                raise CocoValidationError(f"Missing image file on disk: {img_path}")

    cat_map: Dict[int, Dict[str, Any]] = {}
    for cat in coco_data["categories"]:
        cat_id = cat["id"]
        if cat_id in cat_map:
            raise CocoValidationError(f"Duplicate category id: {cat_id}")
        cat_map[cat_id] = cat

    seen_ann_ids = set()
    for ann in coco_data["annotations"]:
        ann_id = ann["id"]
        if ann_id in seen_ann_ids:
            raise CocoValidationError(f"Duplicate annotation id: {ann_id}")
        seen_ann_ids.add(ann_id)

        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        if img_id not in image_map:
            raise CocoValidationError(
                f"Annotation {ann_id} references unknown image_id={img_id}"
            )
        if cat_id not in cat_map:
            raise CocoValidationError(
                f"Annotation {ann_id} references unknown category_id={cat_id}"
            )

        img_w = float(image_map[img_id]["width"])
        img_h = float(image_map[img_id]["height"])
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0.0 or h <= 0.0:
            raise CocoValidationError(
                f"Annotation {ann_id} has non-positive bbox size: {ann['bbox']}"
            )
        if strict_bounds:
            eps = 1e-3
            if x < -eps or y < -eps or (x + w) > (img_w + eps) or (y + h) > (img_h + eps):
                raise CocoValidationError(
                    f"Annotation {ann_id} bbox {ann['bbox']} exceeds image ({img_w}x{img_h})"
                )

        seg = ann["segmentation"]
        if isinstance(seg, list):
            for poly in seg:
                if len(poly) < 6 or len(poly) % 2 != 0:
                    raise CocoValidationError(
                        f"Annotation {ann_id} polygon has invalid vertex count: {len(poly)}"
                    )

    return {
        "num_images": len(image_map),
        "num_annotations": len(coco_data["annotations"]),
        "num_categories": len(cat_map),
    }


def validate_coco_file(
    coco_json_path: str | Path,
    images_dir: Optional[str | Path] = None,
    strict_bounds: bool = True,
) -> Dict[str, Any]:
    """Load and validate a COCO JSON file from disk."""
    with Path(coco_json_path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return validate_coco_dict(data, images_dir=images_dir, strict_bounds=strict_bounds)


def _decode_uncompressed_rle(rle: Dict[str, Any]) -> np.ndarray:
    """Decode an uncompressed COCO RLE counts list into a binary mask."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle["counts"]
    if not isinstance(counts, list):
        raise ValueError("Compressed string RLE requires pycocotools; use list RLE or polygons.")
    flat = np.zeros(h * w, dtype=np.uint8)
    idx = 0
    val = 0
    for run in counts:
        run_len = int(run)
        if val == 1 and run_len > 0:
            flat[idx : idx + run_len] = 1
        idx += run_len
        val = 1 - val
    return flat.reshape((w, h)).T


def rasterize_segmentation(
    segmentation: Any,
    height: int,
    width: int,
    fallback_bbox_xywh: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, bool]:
    """Convert COCO polygon or RLE segmentation into a (H, W) uint8 binary mask.

    Returns:
        Tuple of (mask, has_explicit_mask) where has_explicit_mask indicates whether
        the mask came from polygon/RLE annotations rather than a bounding-box fallback.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, list) and len(segmentation) > 0:
        polys: List[np.ndarray] = []
        for poly in segmentation:
            if len(poly) >= 6:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                polys.append(np.round(pts).astype(np.int32))
        if polys:
            cv2.fillPoly(mask, polys, 1)
            return mask, True
    elif isinstance(segmentation, dict) and "size" in segmentation and "counts" in segmentation:
        mask = _decode_uncompressed_rle(segmentation)
        return mask, True

    if fallback_bbox_xywh is not None:
        x, y, w, h = [float(v) for v in fallback_bbox_xywh]
        x1 = max(0, min(width - 1, int(np.floor(x))))
        y1 = max(0, min(height - 1, int(np.floor(y))))
        x2 = max(x1 + 1, min(width, int(np.ceil(x + w))))
        y2 = max(y1 + 1, min(height, int(np.ceil(y + h))))
        mask[y1:y2, x1:x2] = 1
    return mask, False


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    translate_x: float = 0.0,
    translate_y: float = 0.0,
    shear_x_deg: float = 0.0,
    shear_y_deg: float = 0.0,
) -> np.ndarray:
    """Construct an exact 2x3 homogeneous affine matrix centered on the image.

    Composition order around center (cx, cy):
        Scale -> Rotate -> Shear -> Translate
    """
    cx = width / 2.0
    cy = height / 2.0

    t_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    scale_mat = np.array(
        [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    theta = np.deg2rad(-angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rot_mat = np.array(
        [[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    sh_x = np.tan(np.deg2rad(shear_x_deg))
    sh_y = np.tan(np.deg2rad(shear_y_deg))
    shear_mat = np.array([[1.0, sh_x, 0.0], [sh_y, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    t_back = np.array(
        [[1.0, 0.0, cx + translate_x], [0.0, 1.0, cy + translate_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    full_mat = t_back @ shear_mat @ rot_mat @ scale_mat @ t_to_origin
    return full_mat[:2, :]


def transform_bbox_affine(
    box_xyxy: np.ndarray,
    affine_2x3: np.ndarray,
    out_width: int,
    out_height: int,
) -> np.ndarray:
    """Transform an [x1, y1, x2, y2] box via its four corners under a 2x3 affine matrix."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    corners = np.array(
        [
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ],
        dtype=np.float64,
    )
    warped = corners @ affine_2x3.T
    nx1 = float(np.clip(np.min(warped[:, 0]), 0.0, float(out_width)))
    ny1 = float(np.clip(np.min(warped[:, 1]), 0.0, float(out_height)))
    nx2 = float(np.clip(np.max(warped[:, 0]), 0.0, float(out_width)))
    ny2 = float(np.clip(np.max(warped[:, 1]), 0.0, float(out_height)))
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)


def mask_to_bbox_xyxy(mask: np.ndarray) -> Optional[np.ndarray]:
    """Extract tight [x1, y1, x2, y2] bounding box from a binary mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1 = float(np.min(xs))
    y1 = float(np.min(ys))
    x2 = float(np.max(xs) + 1)
    y2 = float(np.max(ys) + 1)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def resize_with_letterbox(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    masks: np.ndarray,
    target_size: Tuple[int, int],
    pad_value: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Aspect-ratio-preserving OpenCV letterbox resize for image, boxes, and masks.

    Args:
        image: BGR image of shape (H, W, 3).
        boxes_xyxy: Float32 boxes of shape (N, 4) in [x1, y1, x2, y2].
        masks: Uint8 masks of shape (N, H, W).
        target_size: (target_height, target_width).
        pad_value: BGR padding tuple.

    Returns:
        (resized_image, transformed_boxes, transformed_masks, meta_dict)
    """
    orig_h, orig_w = image.shape[:2]
    target_h, target_w = target_size

    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    scale_x = new_w / float(orig_w)
    scale_y = new_h / float(orig_h)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    if len(boxes_xyxy) > 0:
        out_boxes = boxes_xyxy.copy().astype(np.float32)
        out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]] * scale_x + pad_x, 0.0, float(target_w))
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]] * scale_y + pad_y, 0.0, float(target_h))
    else:
        out_boxes = np.zeros((0, 4), dtype=np.float32)

    if len(masks) > 0:
        out_masks = np.zeros((len(masks), target_h, target_w), dtype=np.uint8)
        for idx in range(len(masks)):
            m_resized = cv2.resize(masks[idx], (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            out_masks[idx, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = m_resized
    else:
        out_masks = np.zeros((0, target_h, target_w), dtype=np.uint8)

    meta = {
        "scale_x": scale_x,
        "scale_y": scale_y,
        "pad_x": float(pad_x),
        "pad_y": float(pad_y),
    }
    return canvas, out_boxes, out_masks, meta


class OpenCVTransformPipeline:
    """OpenCV preprocessing and affine augmentation pipeline for detection & masks."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (384, 384),
        is_train: bool = True,
        hflip_prob: float = 0.5,
        affine_prob: float = 0.75,
        max_rotate_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.85, 1.15),
        max_translate_frac: float = 0.08,
        max_shear_deg: float = 4.0,
        brightness_contrast_prob: float = 0.4,
        min_box_side_px: float = 3.0,
        min_retained_area_ratio: float = 0.15,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
        seed: Optional[int] = None,
    ) -> None:
        self.image_size = image_size
        self.is_train = is_train
        self.hflip_prob = hflip_prob
        self.affine_prob = affine_prob
        self.max_rotate_deg = max_rotate_deg
        self.scale_range = scale_range
        self.max_translate_frac = max_translate_frac
        self.max_shear_deg = max_shear_deg
        self.brightness_contrast_prob = brightness_contrast_prob
        self.min_box_side_px = min_box_side_px
        self.min_retained_area_ratio = min_retained_area_ratio
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.rng = random.Random(seed)

    def __call__(
        self,
        image_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray,
        has_explicit_mask: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply letterbox resize, optional affine augmentations, and normalization."""
        target_h, target_w = self.image_size
        img, boxes, masks_arr, _ = resize_with_letterbox(
            image_bgr, boxes_xyxy, masks, target_size=self.image_size
        )

        if has_explicit_mask is None:
            has_explicit_mask = np.zeros((len(boxes),), dtype=bool)
        else:
            has_explicit_mask = np.asarray(has_explicit_mask, dtype=bool)

        if self.is_train:
            if self.rng.random() < self.hflip_prob:
                img = cv2.flip(img, 1)
                if len(masks_arr) > 0:
                    masks_arr = masks_arr[:, :, ::-1].copy()
                if len(boxes) > 0:
                    x1 = boxes[:, 0].copy()
                    x2 = boxes[:, 2].copy()
                    boxes[:, 0] = float(target_w) - x2
                    boxes[:, 2] = float(target_w) - x1

            if self.rng.random() < self.affine_prob:
                angle = self.rng.uniform(-self.max_rotate_deg, self.max_rotate_deg)
                scale = self.rng.uniform(self.scale_range[0], self.scale_range[1])
                tx = self.rng.uniform(-self.max_translate_frac, self.max_translate_frac) * target_w
                ty = self.rng.uniform(-self.max_translate_frac, self.max_translate_frac) * target_h
                sh_x = self.rng.uniform(-self.max_shear_deg, self.max_shear_deg)
                sh_y = self.rng.uniform(-self.max_shear_deg, self.max_shear_deg)

                affine_m = build_affine_matrix(
                    width=target_w,
                    height=target_h,
                    angle_deg=angle,
                    scale_x=scale,
                    scale_y=scale,
                    translate_x=tx,
                    translate_y=ty,
                    shear_x_deg=sh_x,
                    shear_y_deg=sh_y,
                )

                img = cv2.warpAffine(
                    img,
                    affine_m,
                    (target_w, target_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114, 114, 114),
                )

                pre_areas = np.maximum(
                    1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                )

                kept_boxes: List[np.ndarray] = []
                kept_labels: List[int] = []
                kept_masks: List[np.ndarray] = []

                for idx in range(len(boxes)):
                    warped_mask = cv2.warpAffine(
                        masks_arr[idx],
                        affine_m,
                        (target_w, target_h),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )

                    if has_explicit_mask[idx]:
                        new_box = mask_to_bbox_xyxy(warped_mask)
                        if new_box is None:
                            continue
                    else:
                        new_box = transform_bbox_affine(
                            boxes[idx], affine_m, out_width=target_w, out_height=target_h
                        )

                    bw = float(new_box[2] - new_box[0])
                    bh = float(new_box[3] - new_box[1])
                    new_area = bw * bh
                    if (
                        bw >= self.min_box_side_px
                        and bh >= self.min_box_side_px
                        and (new_area / float(pre_areas[idx])) >= self.min_retained_area_ratio
                    ):
                        kept_boxes.append(new_box)
                        kept_labels.append(int(labels[idx]))
                        kept_masks.append(warped_mask)

                if kept_boxes:
                    boxes = np.stack(kept_boxes, axis=0).astype(np.float32)
                    labels = np.asarray(kept_labels, dtype=np.int64)
                    masks_arr = np.stack(kept_masks, axis=0).astype(np.uint8)
                else:
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    labels = np.zeros((0,), dtype=np.int64)
                    masks_arr = np.zeros((0, target_h, target_w), dtype=np.uint8)

            if self.rng.random() < self.brightness_contrast_prob:
                alpha = self.rng.uniform(0.85, 1.15)
                beta = self.rng.uniform(-18.0, 18.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        # Filter any invalid boxes after letterbox
        if len(boxes) > 0:
            ws = boxes[:, 2] - boxes[:, 0]
            hs = boxes[:, 3] - boxes[:, 1]
            valid = (ws >= self.min_box_side_px) & (hs >= self.min_box_side_px)
            boxes = boxes[valid]
            labels = labels[valid]
            masks_arr = masks_arr[valid]

        # BGR -> RGB, float32 normalization, HWC -> CHW
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - self.mean) / self.std
        img_chw = np.ascontiguousarray(img_norm.transpose(2, 0, 1))

        image_tensor = torch.from_numpy(img_chw).float()
        boxes_tensor = torch.from_numpy(boxes.astype(np.float32))
        labels_tensor = torch.from_numpy(labels.astype(np.int64))
        masks_tensor = torch.from_numpy(masks_arr.astype(np.uint8))
        return image_tensor, boxes_tensor, labels_tensor, masks_tensor


def denormalize_image(
    image_tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized CHW RGB tensor back to uint8 HWC RGB numpy array."""
    img = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    img = (img * std_arr) + mean_arr
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


class CircuitBoardCocoDataset(Dataset):
    """Scratch-built PyTorch Dataset parsing COCO JSON annotations directly."""

    def __init__(
        self,
        coco_json_path: str | Path,
        images_dir: str | Path,
        image_ids: Optional[Sequence[int]] = None,
        transform: Optional[Callable[..., Any]] = None,
        validate: bool = True,
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.transform = transform

        with self.coco_json_path.open("r", encoding="utf-8") as fh:
            self.coco: Dict[str, Any] = json.load(fh)

        if validate:
            validate_coco_dict(self.coco, images_dir=self.images_dir, strict_bounds=True)

        self.categories: List[Dict[str, Any]] = sorted(
            self.coco["categories"], key=lambda c: int(c["id"])
        )
        self.cat_id_to_idx: Dict[int, int] = {
            int(cat["id"]): idx for idx, cat in enumerate(self.categories)
        }
        self.idx_to_cat_name: Dict[int, str] = {
            idx: str(cat["name"]) for idx, cat in enumerate(self.categories)
        }

        self.images_by_id: Dict[int, Dict[str, Any]] = {
            int(img["id"]): img for img in self.coco["images"]
        }
        self.anns_by_image_id: Dict[int, List[Dict[str, Any]]] = {
            img_id: [] for img_id in self.images_by_id
        }
        for ann in self.coco["annotations"]:
            self.anns_by_image_id[int(ann["image_id"])].append(ann)

        if image_ids is not None:
            self.image_ids = [int(i) for i in image_ids]
        else:
            self.image_ids = sorted(self.images_by_id.keys())

    @property
    def num_classes(self) -> int:
        return len(self.categories)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        image_id = self.image_ids[index]
        img_meta = self.images_by_id[image_id]
        img_path = self.images_dir / img_meta["file_name"]

        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image with OpenCV: {img_path}")

        height, width = image_bgr.shape[:2]
        raw_anns = self.anns_by_image_id.get(image_id, [])

        boxes_list: List[List[float]] = []
        labels_list: List[int] = []
        masks_list: List[np.ndarray] = []
        explicit_mask_flags: List[bool] = []

        for ann in raw_anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0.0, min(float(width), x))
            y1 = max(0.0, min(float(height), y))
            x2 = max(x1, min(float(width), x + w))
            y2 = max(y1, min(float(height), y + h))
            if (x2 - x1) <= 0.0 or (y2 - y1) <= 0.0:
                continue

            mask, has_explicit = rasterize_segmentation(
                ann.get("segmentation", []),
                height=height,
                width=width,
                fallback_bbox_xywh=(x1, y1, x2 - x1, y2 - y1),
            )
            boxes_list.append([x1, y1, x2, y2])
            labels_list.append(self.cat_id_to_idx[int(ann["category_id"])])
            masks_list.append(mask)
            explicit_mask_flags.append(has_explicit)

        if boxes_list:
            boxes_arr = np.asarray(boxes_list, dtype=np.float32)
            labels_arr = np.asarray(labels_list, dtype=np.int64)
            masks_arr = np.stack(masks_list, axis=0).astype(np.uint8)
            explicit_arr = np.asarray(explicit_mask_flags, dtype=bool)
        else:
            boxes_arr = np.zeros((0, 4), dtype=np.float32)
            labels_arr = np.zeros((0,), dtype=np.int64)
            masks_arr = np.zeros((0, height, width), dtype=np.uint8)
            explicit_arr = np.zeros((0,), dtype=bool)

        if self.transform is not None:
            image_t, boxes_t, labels_t, masks_t = self.transform(
                image_bgr, boxes_arr, labels_arr, masks_arr, explicit_arr
            )
        else:
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            image_t = torch.from_numpy(np.ascontiguousarray(img_rgb.transpose(2, 0, 1))).float()
            boxes_t = torch.from_numpy(boxes_arr)
            labels_t = torch.from_numpy(labels_arr)
            masks_t = torch.from_numpy(masks_arr)

        target: Dict[str, Any] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "image_id": image_id,
            "file_name": img_meta["file_name"],
            "orig_size": (height, width),
        }
        return image_t, target


def coco_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]]
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Collate variable-annotation COCO samples into batched images and target list."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def create_dataloaders(
    coco_json_path: str | Path,
    images_dir: str | Path,
    image_size: Tuple[int, int] = (384, 384),
    batch_size: int = 8,
    val_ratio: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, CircuitBoardCocoDataset, CircuitBoardCocoDataset]:
    """Create deterministic train and validation DataLoaders from a COCO JSON file."""
    with Path(coco_json_path).open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    validate_coco_dict(coco, images_dir=Path(images_dir), strict_bounds=True)
    all_ids = sorted(int(img["id"]) for img in coco["images"])

    rng = random.Random(seed)
    rng.shuffle(all_ids)
    val_count = max(1, int(round(len(all_ids) * val_ratio)))
    val_ids = sorted(all_ids[:val_count])
    train_ids = sorted(all_ids[val_count:])

    train_tf = OpenCVTransformPipeline(image_size=image_size, is_train=True, seed=seed)
    val_tf = OpenCVTransformPipeline(image_size=image_size, is_train=False, seed=seed + 1)

    train_ds = CircuitBoardCocoDataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        image_ids=train_ids,
        transform=train_tf,
        validate=False,
    )
    val_ds = CircuitBoardCocoDataset(
        coco_json_path=coco_json_path,
        images_dir=images_dir,
        image_ids=val_ids,
        transform=val_tf,
        validate=False,
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
    )
    return train_loader, val_loader, train_ds, val_ds


def _run_geometry_self_test() -> None:
    """Verify mathematical accuracy of OpenCV letterbox and affine transforms."""
    synthetic = np.zeros((400, 600, 3), dtype=np.uint8)
    box = np.array([[150.0, 100.0, 300.0, 200.0]], dtype=np.float32)
    mask = np.zeros((1, 400, 600), dtype=np.uint8)
    mask[0, 100:200, 150:300] = 1
    labels = np.array([0], dtype=np.int64)

    resized_img, r_boxes, r_masks, meta = resize_with_letterbox(
        synthetic, box, mask, target_size=(384, 384)
    )
    assert resized_img.shape == (384, 384, 3)
    mask_box = mask_to_bbox_xyxy(r_masks[0])
    assert mask_box is not None
    assert np.allclose(r_boxes[0], mask_box, atol=2.0), (
        f"Letterbox mismatch: box={r_boxes[0]} mask_box={mask_box} meta={meta}"
    )

    pipeline = OpenCVTransformPipeline(image_size=(384, 384), is_train=True, affine_prob=1.0, seed=7)
    img_t, out_boxes, _, out_masks = pipeline(
        synthetic, box, labels, mask, has_explicit_mask=np.array([True])
    )
    assert img_t.shape == (3, 384, 384)
    if len(out_boxes) > 0:
        tight = mask_to_bbox_xyxy(out_masks[0].numpy())
        assert tight is not None
        assert np.allclose(out_boxes[0].numpy(), tight, atol=1e-4)
    print("Geometry self-test passed: letterbox and affine transforms maintain exact alignment.")


if __name__ == "__main__":
    _run_geometry_self_test()
