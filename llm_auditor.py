"""Agentic RAG Data Auditor with FAISS vector retrieval and OpenAI tool calling.

Ingests the Phase 1 COCO JSON annotation file and Phase 2 training metrics log,
chunks and embeds them into a persistent FAISS vector store, and provides an
agentic natural-language auditing interface backed by custom Python tools for
bounding-box area inspection, class imbalance analysis, and training diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import joblib
import numpy as np
import torch
from openai import OpenAI
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_audit_chunks(
    coco_json_path: Path,
    metrics_log_path: Optional[Path] = None,
    images_per_chunk: int = 5,
) -> List[Dict[str, Any]]:
    """Convert COCO JSON annotations and training metrics log into structured RAG chunks."""
    with coco_json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    images_by_id = {int(img["id"]): img for img in coco["images"]}
    cats_by_id = {int(cat["id"]): cat["name"] for cat in coco["categories"]}
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    cat_counts: Counter[int] = Counter()
    cat_areas: Dict[int, List[float]] = defaultdict(list)

    for ann in coco["annotations"]:
        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        anns_by_img[img_id].append(ann)
        cat_counts[cat_id] += 1
        _, _, bw, bh = [float(v) for v in ann["bbox"]]
        cat_areas[cat_id].append(bw * bh)

    widths = [int(img["width"]) for img in coco["images"]]
    heights = [int(img["height"]) for img in coco["images"]]
    num_imgs = len(coco["images"])
    num_anns = len(coco["annotations"])
    empty_imgs = sum(1 for img_id in images_by_id if len(anns_by_img[img_id]) == 0)

    chunks: List[Dict[str, Any]] = []

    # 1. Global dataset summary chunk
    chunks.append(
        {
            "chunk_id": "coco_global_summary",
            "source": str(coco_json_path),
            "section": "dataset_overview",
            "text": (
                f"COCO Dataset Global Summary: {num_imgs} images, {num_anns} total annotations, "
                f"{len(cats_by_id)} categories ({list(cats_by_id.values())}). "
                f"Average annotations per image: {num_anns / max(1, num_imgs):.2f}. "
                f"Images with zero annotations: {empty_imgs}. "
                f"Image width range: {min(widths)}..{max(widths)} px (median {int(np.median(widths))}). "
                f"Image height range: {min(heights)}..{max(heights)} px (median {int(np.median(heights))})."
            ),
        }
    )

    # 2. Per-category statistical chunks
    for cat_id, cat_name in sorted(cats_by_id.items()):
        count = cat_counts.get(cat_id, 0)
        share = (100.0 * count / max(1, num_anns))
        areas = cat_areas.get(cat_id, [])
        if areas:
            area_stats = (
                f"area_px min={min(areas):.1f}, median={float(np.median(areas)):.1f}, "
                f"mean={float(np.mean(areas)):.1f}, max={max(areas):.1f}"
            )
        else:
            area_stats = "no annotations"
        chunks.append(
            {
                "chunk_id": f"coco_category_{cat_id}",
                "source": str(coco_json_path),
                "section": "category_summary",
                "text": (
                    f"Category '{cat_name}' (id={cat_id}): count={count} ({share:.2f}% of all annotations), "
                    f"{area_stats}."
                ),
            }
        )

    # 3. Batched per-image annotation chunks
    sorted_img_ids = sorted(images_by_id.keys())
    for start in range(0, len(sorted_img_ids), images_per_chunk):
        batch_ids = sorted_img_ids[start : start + images_per_chunk]
        lines: List[str] = []
        for img_id in batch_ids:
            img = images_by_id[img_id]
            w, h = int(img["width"]), int(img["height"])
            img_area = float(max(1, w * h))
            anns = anns_by_img.get(img_id, [])
            ann_desc: List[str] = []
            for ann in anns:
                bx, by, bw, bh = [float(v) for v in ann["bbox"]]
                box_area = bw * bh
                rel_pct = 100.0 * box_area / img_area
                cname = cats_by_id.get(int(ann["category_id"]), "unknown")
                flag = " [SMALL_BBOX]" if (box_area < 1024.0 or rel_pct < 0.5) else ""
                ann_desc.append(
                    f"ann#{ann['id']}({cname}, bbox=[{bx:.1f},{by:.1f},{bw:.1f},{bh:.1f}], "
                    f"area={box_area:.1f}px/{rel_pct:.2f}%{flag})"
                )
            ann_summary = "; ".join(ann_desc) if ann_desc else "NO_ANNOTATIONS"
            lines.append(
                f"Image id={img_id} file={img['file_name']} size={w}x{h} count={len(anns)}: {ann_summary}"
            )
        chunks.append(
            {
                "chunk_id": f"coco_images_{batch_ids[0]}_{batch_ids[-1]}",
                "source": str(coco_json_path),
                "section": "image_annotations",
                "text": "\n".join(lines),
            }
        )

    # 4. Training metrics log chunks
    if metrics_log_path is not None and metrics_log_path.is_file():
        epoch_lines: List[str] = []
        with metrics_log_path.open("r", encoding="utf-8") as fh:
            for line_idx, raw_line in enumerate(fh):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                rec = json.loads(raw_line)
                ev = rec.get("event")
                if ev == "training_start":
                    chunks.append(
                        {
                            "chunk_id": "train_config",
                            "source": str(metrics_log_path),
                            "section": "training_config",
                            "text": (
                                f"Training Configuration: model={rec.get('model')}, "
                                f"params={rec.get('num_parameters')}, device={rec.get('device')}, "
                                f"train_samples={rec.get('train_samples')}, val_samples={rec.get('val_samples')}, "
                                f"image_size={rec.get('image_size')}, batch_size={rec.get('batch_size')}, "
                                f"epochs={rec.get('epochs')}, initial_lr={rec.get('initial_lr')}."
                            ),
                        }
                    )
                elif ev == "epoch_metrics":
                    epoch_lines.append(
                        f"Epoch {rec['epoch']}: train_loss={rec['train_total_loss']:.4f} "
                        f"(box={rec['train_box_loss']:.4f}, obj={rec['train_obj_loss']:.4f}, cls={rec['train_cls_loss']:.4f}), "
                        f"val_loss={rec['val_total_loss']:.4f}, val_mean_iou={rec['val_mean_iou']:.4f}, "
                        f"val_cls_acc={rec['val_cls_acc']:.4f}, val_p50={rec['val_precision_50']:.4f}, "
                        f"val_r50={rec['val_recall_50']:.4f}, lr={rec['learning_rate']:.6f}, is_best={rec['is_best']}"
                    )
                elif ev == "training_end":
                    chunks.append(
                        {
                            "chunk_id": "train_end_summary",
                            "source": str(metrics_log_path),
                            "section": "training_summary",
                            "text": (
                                f"Training Completion: stopped_early={rec.get('stopped_early')}, "
                                f"best_epoch={rec.get('best_epoch')}, best_val_loss={rec.get('best_val_loss'):.4f}, "
                                f"checkpoint={rec.get('checkpoint_path')}."
                            ),
                        }
                    )

        for start in range(0, len(epoch_lines), 4):
            batch = epoch_lines[start : start + 4]
            chunks.append(
                {
                    "chunk_id": f"train_epochs_{start + 1}_{start + len(batch)}",
                    "source": str(metrics_log_path),
                    "section": "training_epochs",
                    "text": "\n".join(batch),
                }
            )

    return chunks


class FaissAuditVectorStore:
    """FAISS IndexFlatIP vector store backed by OpenAI or local TF-IDF+SVD embeddings."""

    def __init__(
        self,
        store_dir: Path,
        client: Optional[OpenAI] = None,
        embed_backend: str = "openai",
        embed_model: str = "text-embedding-3-small",
        local_dim: int = 64,
    ) -> None:
        self.client = client
        self.store_dir = store_dir
        self.embed_backend = embed_backend
        self.embed_model = embed_model
        self.local_dim = local_dim
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None

    def _fit_and_embed_texts(self, texts: List[str], batch_size: int = 48) -> np.ndarray:
        if self.embed_backend == "local":
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=4096)
            tfidf = self._vectorizer.fit_transform(texts)
            n_comp = min(self.local_dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
            n_comp = max(2, n_comp)
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(tfidf).astype(np.float32)
            faiss.normalize_L2(dense)
            return dense

        if self.client is None:
            raise ValueError("OpenAI client is required when embed_backend='openai'.")
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.embed_model, input=batch)
            for item in resp.data:
                vectors.append(item.embedding)
        arr = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embed_backend == "local":
            if self._vectorizer is None or self._svd is None:
                raise RuntimeError("Local embedder is not initialized.")
            tfidf = self._vectorizer.transform([query])
            dense = self._svd.transform(tfidf).astype(np.float32)
            faiss.normalize_L2(dense)
            return dense

        if self.client is None:
            raise ValueError("OpenAI client is required when embed_backend='openai'.")
        resp = self.client.embeddings.create(model=self.embed_model, input=[query])
        arr = np.asarray([resp.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr

    def build_or_load(
        self,
        chunks: List[Dict[str, Any]],
        fingerprint: str,
        force_rebuild: bool = False,
    ) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.store_dir / "index.faiss"
        meta_path = self.store_dir / "chunks_meta.json"
        local_model_path = self.store_dir / "local_embedder.joblib"

        if not force_rebuild and index_path.is_file() and meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as fh:
                saved = json.load(fh)
            if (
                saved.get("fingerprint") == fingerprint
                and saved.get("embed_backend") == self.embed_backend
                and saved.get("embed_model") == self.embed_model
            ):
                if self.embed_backend == "local":
                    if local_model_path.is_file():
                        embedder = joblib.load(local_model_path)
                        self._vectorizer = embedder["vectorizer"]
                        self._svd = embedder["svd"]
                        self.index = faiss.read_index(str(index_path))
                        self.chunks = saved["chunks"]
                        return
                else:
                    self.index = faiss.read_index(str(index_path))
                    self.chunks = saved["chunks"]
                    return

        texts = [c["text"] for c in chunks]
        embeddings = self._fit_and_embed_texts(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index = index
        self.chunks = chunks

        faiss.write_index(index, str(index_path))
        if self.embed_backend == "local":
            joblib.dump({"vectorizer": self._vectorizer, "svd": self._svd}, local_model_path)
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "fingerprint": fingerprint,
                    "embed_backend": self.embed_backend,
                    "embed_model": self.embed_model,
                    "chunks": chunks,
                },
                fh,
                indent=2,
            )

    def retrieve(self, query: str, top_k: int = 6) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index is None or not self.chunks:
            raise RuntimeError("Vector store is not initialized.")
        q_vec = self._embed_query(query)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)
        results: List[Tuple[float, Dict[str, Any]]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((float(score), self.chunks[int(idx)]))
        return results


class AuditToolkit:
    """Custom Python tools callable by the LLM to inspect COCO JSON and logs."""

    def __init__(self, coco_json_path: Path, metrics_log_path: Optional[Path] = None) -> None:
        self.coco_json_path = coco_json_path
        self.metrics_log_path = metrics_log_path

    def _load_coco(self) -> Dict[str, Any]:
        with self.coco_json_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def compute_bbox_area_audit(
        self,
        small_area_px_threshold: float = 1024.0,
        small_rel_area_threshold: float = 0.005,
        top_n: int = 12,
    ) -> Dict[str, Any]:
        """Parse COCO JSON, compute exact bbox areas, and flag suspiciously small boxes."""
        coco = self._load_coco()
        images = {int(img["id"]): img for img in coco["images"]}
        cats = {int(c["id"]): c["name"] for c in coco["categories"]}

        small_boxes: List[Dict[str, Any]] = []
        area_mismatches: List[Dict[str, Any]] = []
        out_of_bounds: List[Dict[str, Any]] = []
        all_areas_px: List[float] = []
        per_cat_small: Counter[str] = Counter()
        per_cat_total: Counter[str] = Counter()

        for ann in coco["annotations"]:
            img = images[int(ann["image_id"])]
            img_w, img_h = float(img["width"]), float(img["height"])
            img_area = max(1.0, img_w * img_h)
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            computed_area = bw * bh
            declared_area = float(ann["area"])
            rel_area = computed_area / img_area
            cname = cats.get(int(ann["category_id"]), "unknown")

            all_areas_px.append(computed_area)
            per_cat_total[cname] += 1

            if abs(computed_area - declared_area) > max(1.0, 0.01 * computed_area) and not ann.get(
                "segmentation"
            ):
                area_mismatches.append(
                    {
                        "ann_id": ann["id"],
                        "declared_area": round(declared_area, 2),
                        "computed_area": round(computed_area, 2),
                    }
                )

            if x < -1e-3 or y < -1e-3 or (x + bw) > (img_w + 1e-3) or (y + bh) > (img_h + 1e-3):
                out_of_bounds.append(
                    {"ann_id": ann["id"], "image_id": ann["image_id"], "bbox": ann["bbox"]}
                )

            if computed_area < small_area_px_threshold or rel_area < small_rel_area_threshold:
                per_cat_small[cname] += 1
                small_boxes.append(
                    {
                        "ann_id": ann["id"],
                        "image_id": ann["image_id"],
                        "file_name": img["file_name"],
                        "category": cname,
                        "bbox": [round(v, 2) for v in (x, y, bw, bh)],
                        "area_px": round(computed_area, 2),
                        "relative_area_pct": round(rel_area * 100.0, 4),
                    }
                )

        small_boxes.sort(key=lambda item: item["area_px"])
        areas_arr = np.asarray(all_areas_px, dtype=np.float64) if all_areas_px else np.zeros(1)
        return {
            "total_annotations": len(coco["annotations"]),
            "thresholds": {
                "small_area_px_threshold": small_area_px_threshold,
                "small_rel_area_threshold_pct": small_rel_area_threshold * 100.0,
            },
            "global_area_px_stats": {
                "min": round(float(np.min(areas_arr)), 2),
                "p10": round(float(np.percentile(areas_arr, 10)), 2),
                "median": round(float(np.median(areas_arr)), 2),
                "mean": round(float(np.mean(areas_arr)), 2),
                "p90": round(float(np.percentile(areas_arr, 90)), 2),
                "max": round(float(np.max(areas_arr)), 2),
            },
            "suspiciously_small_count": len(small_boxes),
            "suspiciously_small_pct": round(
                100.0 * len(small_boxes) / max(1, len(coco["annotations"])), 2
            ),
            "small_boxes_by_category": {
                k: {
                    "small_count": per_cat_small.get(k, 0),
                    "total_count": per_cat_total[k],
                    "small_pct": round(100.0 * per_cat_small.get(k, 0) / max(1, per_cat_total[k]), 2),
                }
                for k in sorted(per_cat_total)
            },
            "smallest_examples": small_boxes[:top_n],
            "out_of_bounds_count": len(out_of_bounds),
            "bbox_area_mismatch_count": len(area_mismatches),
        }

    def analyze_class_imbalance(self) -> Dict[str, Any]:
        """Compute class frequencies, imbalance ratio, entropy, and empty-image stats."""
        coco = self._load_coco()
        cats = {int(c["id"]): c["name"] for c in coco["categories"]}
        counts: Counter[int] = Counter()
        img_presence: Dict[int, set[int]] = defaultdict(set)

        for ann in coco["annotations"]:
            cid = int(ann["category_id"])
            counts[cid] += 1
            img_presence[cid].add(int(ann["image_id"]))

        total_anns = sum(counts.values())
        total_imgs = len(coco["images"])
        nonzero_counts = [counts.get(cid, 0) for cid in cats if counts.get(cid, 0) > 0]
        max_c = max(nonzero_counts) if nonzero_counts else 0
        min_c = min(nonzero_counts) if nonzero_counts else 0
        imbalance_ratio = float(max_c / min_c) if min_c > 0 else float("inf")

        probs = [c / max(1, total_anns) for c in nonzero_counts]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        max_entropy = math.log2(len(cats)) if len(cats) > 1 else 1.0
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 1.0

        distribution = []
        for cid, cname in sorted(cats.items()):
            c = counts.get(cid, 0)
            distribution.append(
                {
                    "category_id": cid,
                    "category_name": cname,
                    "annotation_count": c,
                    "share_pct": round(100.0 * c / max(1, total_anns), 2),
                    "images_containing_class": len(img_presence.get(cid, set())),
                    "image_coverage_pct": round(
                        100.0 * len(img_presence.get(cid, set())) / max(1, total_imgs), 2
                    ),
                }
            )

        annotated_imgs = {int(ann["image_id"]) for ann in coco["annotations"]}
        return {
            "total_images": total_imgs,
            "annotated_images": len(annotated_imgs),
            "unannotated_images": total_imgs - len(annotated_imgs),
            "total_annotations": total_anns,
            "imbalance_ratio_max_over_min": round(imbalance_ratio, 2)
            if math.isfinite(imbalance_ratio)
            else "inf (missing class)",
            "normalized_shannon_entropy": round(norm_entropy, 4),
            "severity": (
                "HIGH" if (not math.isfinite(imbalance_ratio) or imbalance_ratio >= 5.0)
                else ("MODERATE" if imbalance_ratio >= 2.5 else "LOW")
            ),
            "per_class_distribution": distribution,
        }

    def inspect_image_annotations(
        self,
        image_id: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return full metadata and computed box geometries for one image."""
        coco = self._load_coco()
        cats = {int(c["id"]): c["name"] for c in coco["categories"]}
        target_img = None
        for img in coco["images"]:
            if image_id is not None and int(img["id"]) == int(image_id):
                target_img = img
                break
            if file_name is not None and img["file_name"] == file_name:
                target_img = img
                break

        if target_img is None:
            return {"error": f"Image not found for image_id={image_id}, file_name={file_name}"}

        img_area = float(target_img["width"] * target_img["height"])
        anns = []
        for ann in coco["annotations"]:
            if int(ann["image_id"]) == int(target_img["id"]):
                x, y, w, h = [float(v) for v in ann["bbox"]]
                area_px = w * h
                anns.append(
                    {
                        "ann_id": ann["id"],
                        "category": cats.get(int(ann["category_id"]), "unknown"),
                        "bbox_xywh": [round(v, 2) for v in (x, y, w, h)],
                        "area_px": round(area_px, 2),
                        "relative_area_pct": round(100.0 * area_px / max(1.0, img_area), 4),
                        "aspect_ratio_w_over_h": round(w / max(1e-6, h), 3),
                    }
                )
        return {
            "image_id": target_img["id"],
            "file_name": target_img["file_name"],
            "width": target_img["width"],
            "height": target_img["height"],
            "num_annotations": len(anns),
            "annotations": anns,
        }

    def analyze_training_metrics(self) -> Dict[str, Any]:
        """Parse training_metrics.log and summarize convergence, LR, and overfitting."""
        if self.metrics_log_path is None or not self.metrics_log_path.is_file():
            return {"error": f"Training metrics log not found at {self.metrics_log_path}"}

        start_rec: Dict[str, Any] = {}
        end_rec: Dict[str, Any] = {}
        epochs: List[Dict[str, Any]] = []

        with self.metrics_log_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                rec = json.loads(raw_line)
                ev = rec.get("event")
                if ev == "training_start":
                    start_rec = rec
                elif ev == "epoch_metrics":
                    epochs.append(rec)
                elif ev == "training_end":
                    end_rec = rec

        if not epochs:
            return {"error": "No epoch metrics recorded in log."}

        first = epochs[0]
        last = epochs[-1]
        best = min(epochs, key=lambda e: e["val_total_loss"])
        gen_gap = last["val_total_loss"] - last["train_total_loss"]

        return {
            "model": start_rec.get("model"),
            "num_parameters": start_rec.get("num_parameters"),
            "epochs_completed": len(epochs),
            "initial_epoch": {
                "epoch": first["epoch"],
                "train_total_loss": round(first["train_total_loss"], 4),
                "val_total_loss": round(first["val_total_loss"], 4),
                "val_mean_iou": round(first["val_mean_iou"], 4),
                "val_cls_acc": round(first["val_cls_acc"], 4),
            },
            "best_epoch": {
                "epoch": best["epoch"],
                "val_total_loss": round(best["val_total_loss"], 4),
                "val_mean_iou": round(best["val_mean_iou"], 4),
                "val_cls_acc": round(best["val_cls_acc"], 4),
                "val_precision_50": round(best["val_precision_50"], 4),
                "val_recall_50": round(best["val_recall_50"], 4),
            },
            "final_epoch": {
                "epoch": last["epoch"],
                "train_total_loss": round(last["train_total_loss"], 4),
                "val_total_loss": round(last["val_total_loss"], 4),
                "val_mean_iou": round(last["val_mean_iou"], 4),
                "val_cls_acc": round(last["val_cls_acc"], 4),
                "learning_rate": round(last["learning_rate"], 6),
            },
            "generalization_gap_val_minus_train": round(gen_gap, 4),
            "stopped_early": end_rec.get("stopped_early", False),
        }


OPENAI_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "compute_bbox_area_audit",
            "description": (
                "Parse the COCO JSON annotation file, compute exact bounding box pixel "
                "areas and relative image-area percentages, and identify suspiciously small "
                "or out-of-bounds bounding boxes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "small_area_px_threshold": {
                        "type": "number",
                        "description": "Minimum pixel area threshold below which a box is flagged small (default 1024).",
                    },
                    "small_rel_area_threshold": {
                        "type": "number",
                        "description": "Minimum relative area fraction of image area (default 0.005 = 0.5%).",
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Number of smallest bounding box examples to return (default 12).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_class_imbalance",
            "description": (
                "Compute per-category annotation counts, share percentages, image coverage, "
                "imbalance ratio (max/min), and normalized Shannon entropy from the COCO JSON."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image_annotations",
            "description": "Inspect all COCO annotations and computed box areas for a specific image_id or file_name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_id": {"type": "integer", "description": "COCO image id."},
                    "file_name": {"type": "string", "description": "Image filename (e.g. pcb_0001.jpg)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_training_metrics",
            "description": (
                "Parse training_metrics.log to inspect initial/best/final loss curves, "
                "validation IoU/accuracy, learning rate decay, overfitting gap, and early stopping."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class LocalTransformersChatBackend:
    """Free offline/local tool-calling chat backend using HuggingFace Transformers."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 450) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        print(f"Loading free local LLM '{model_id}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()

    @staticmethod
    def _extract_tool_calls(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
        pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
        calls: List[Dict[str, Any]] = []
        for match in pattern.finditer(raw_text):
            try:
                payload = json.loads(match.group(1))
                name = str(payload.get("name", "")).strip()
                args = payload.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                if name:
                    calls.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
            except json.JSONDecodeError:
                continue
        clean_text = pattern.sub("", raw_text).strip()
        return clean_text, calls

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out_ids = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out_ids[0][encoded["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return self._extract_tool_calls(decoded)


class AgenticDataAuditor:
    """RAG + Function-Calling auditor supporting free local LLM or OpenAI API."""

    def __init__(
        self,
        vector_store: FaissAuditVectorStore,
        toolkit: AuditToolkit,
        llm_backend: str = "local",
        client: Optional[OpenAI] = None,
        chat_model: str = "gpt-4o-mini",
        local_backend: Optional[LocalTransformersChatBackend] = None,
    ) -> None:
        self.vector_store = vector_store
        self.toolkit = toolkit
        self.llm_backend = llm_backend
        self.client = client
        self.chat_model = chat_model
        self.local_backend = local_backend

    def _dispatch_tool(self, name: str, raw_args: str | Dict[str, Any]) -> str:
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            args = json.loads(raw_args) if raw_args else {}
        if name == "compute_bbox_area_audit":
            res = self.toolkit.compute_bbox_area_audit(**args)
        elif name == "analyze_class_imbalance":
            res = self.toolkit.analyze_class_imbalance()
        elif name == "inspect_image_annotations":
            res = self.toolkit.inspect_image_annotations(**args)
        elif name == "analyze_training_metrics":
            res = self.toolkit.analyze_training_metrics()
        else:
            res = {"error": f"Unknown tool: {name}"}
        return json.dumps(res, indent=2)

    def ask(self, query: str, top_k: int = 5, max_tool_rounds: int = 5) -> Dict[str, Any]:
        """Run RAG retrieval followed by multi-turn function calling."""
        retrieved = self.vector_store.retrieve(query, top_k=top_k)
        context_blocks = [
            f"[{chunk['chunk_id']} | score={score:.3f} | section={chunk['section']}]\n{chunk['text']}"
            for score, chunk in retrieved
        ]
        rag_context = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "You are a precise ML Data Quality & Vision Training Auditor.\n"
            "You MUST select the exact matching tool(s) before answering:\n"
            "- Bounding box areas, small boxes, or out-of-bounds checks -> call `compute_bbox_area_audit`.\n"
            "- Details of a specific image_id or file_name -> call `inspect_image_annotations`.\n"
            "- Category counts, shares, or class imbalance -> call `analyze_class_imbalance`.\n"
            "- Training/val loss, IoU, accuracy, LR, or early stopping -> call `analyze_training_metrics`.\n"
            "You may call multiple tools in sequence if the query covers multiple topics.\n"
            "STRICT RULE: Report ONLY exact numbers returned by your tools and retrieved RAG chunks "
            "(cite chunk IDs like [coco_global_summary] or [train_end_summary]). Never invent numbers."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Retrieved Context Chunks:\n{rag_context}\n\n"
                    f"User Audit Query: {query}"
                ),
            },
        ]

        tool_trace: List[Dict[str, Any]] = []
        for _ in range(max_tool_rounds):
            if self.llm_backend == "local":
                assert self.local_backend is not None
                clean_text, parsed_calls = self.local_backend.generate(
                    messages=messages,
                    tools=OPENAI_TOOL_DEFINITIONS,
                )
                assistant_entry: Dict[str, Any] = {
                    "role": "assistant",
                    "content": clean_text,
                }
                if parsed_calls:
                    assistant_entry["tool_calls"] = [
                        {
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["arguments"],
                            },
                        }
                        for tc in parsed_calls
                    ]
                messages.append(assistant_entry)

                if not parsed_calls:
                    return {
                        "query": query,
                        "retrieved_chunks": [
                            {"chunk_id": c["chunk_id"], "score": round(s, 4)} for s, c in retrieved
                        ],
                        "tool_calls": tool_trace,
                        "answer": clean_text,
                    }

                for tc in parsed_calls:
                    t_name = tc["name"]
                    t_args = tc["arguments"]
                    t_result = self._dispatch_tool(t_name, t_args)
                    tool_trace.append(
                        {
                            "tool": t_name,
                            "arguments": t_args,
                            "result_preview": t_result[:600] + ("..." if len(t_result) > 600 else ""),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "name": t_name,
                            "content": t_result,
                        }
                    )
            else:
                assert self.client is not None
                resp = self.client.chat.completions.create(
                    model=self.chat_model,
                    messages=messages,
                    tools=OPENAI_TOOL_DEFINITIONS,
                    tool_choice="auto",
                    temperature=0.1,
                )
                msg = resp.choices[0].message

                assistant_entry = {
                    "role": "assistant",
                    "content": msg.content or "",
                }
                if msg.tool_calls:
                    assistant_entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                messages.append(assistant_entry)

                if not msg.tool_calls:
                    return {
                        "query": query,
                        "retrieved_chunks": [
                            {"chunk_id": c["chunk_id"], "score": round(s, 4)} for s, c in retrieved
                        ],
                        "tool_calls": tool_trace,
                        "answer": msg.content or "",
                    }

                for tc in msg.tool_calls:
                    t_name = tc.function.name
                    t_args = tc.function.arguments
                    t_result = self._dispatch_tool(t_name, t_args)
                    tool_trace.append(
                        {
                            "tool": t_name,
                            "arguments": json.loads(t_args) if t_args else {},
                            "result_preview": t_result[:600] + ("..." if len(t_result) > 600 else ""),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": t_result,
                        }
                    )

        return {
            "query": query,
            "retrieved_chunks": [
                {"chunk_id": c["chunk_id"], "score": round(s, 4)} for s, c in retrieved
            ],
            "tool_calls": tool_trace,
            "answer": "Reached maximum tool-calling iterations without final response.",
        }


DEMO_QUERIES: List[str] = [
    (
        "Scenario 1 (Bounding Box Area & Anomaly Audit): Analyze the COCO annotations to "
        "identify suspiciously small bounding boxes (< 1024 px^2 or < 0.5% of image area), "
        "check for out-of-bounds boxes, and inspect the smallest annotated image in detail."
    ),
    (
        "Scenario 2 (Class Imbalance Audit): Evaluate the dataset's class distribution and "
        "imbalance severity across all circuit board component categories, and recommend "
        "concrete sampling or loss-weighting adjustments."
    ),
    (
        "Scenario 3 (Dataset Health vs Training Convergence): Inspect the Phase 2 PyTorch "
        "training metrics log (loss convergence, validation IoU, classification accuracy, "
        "LR schedule, and early stopping status) and correlate them with the dataset's "
        "class imbalance."
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agentic RAG Data Auditor over COCO JSON and training metrics."
    )
    parser.add_argument("--annotations", type=str, default="data/annotations.json")
    parser.add_argument("--metrics-log", type=str, default="outputs/training_metrics.log")
    parser.add_argument("--vector-store-dir", type=str, default="outputs/vector_store")
    parser.add_argument(
        "--llm-backend",
        type=str,
        choices=["local", "openai"],
        default="local",
        help="LLM backend for RAG + tool calling ('local' free HuggingFace Qwen2.5 or 'openai').",
    )
    parser.add_argument("--local-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--chat-model", type=str, default="gpt-4o-mini")
    parser.add_argument(
        "--embed-backend",
        type=str,
        choices=["auto", "openai", "local"],
        default="auto",
        help="Embedding backend for FAISS indexing ('auto' matches --llm-backend).",
    )
    parser.add_argument("--embed-model", type=str, default="text-embedding-3-small")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--demo", action="store_true", help="Run multi-scenario tool-call demo.")
    parser.add_argument(
        "--verify-local",
        action="store_true",
        help="Run local FAISS retrieval + Python audit tool verification without loading an LLM.",
    )
    parser.add_argument("--query", type=str, default=None, help="Single audit question.")
    parser.add_argument("--interactive", action="store_true", help="Interactive audit loop.")
    parser.add_argument("--demo-log-out", type=str, default="outputs/auditor_demo_log.txt")
    args = parser.parse_args()

    coco_path = Path(args.annotations)
    metrics_path = Path(args.metrics_log)
    store_dir = Path(args.vector_store_dir)

    chunks = build_audit_chunks(coco_path, metrics_log_path=metrics_path)
    fp_input = _file_sha256(coco_path) + (
        _file_sha256(metrics_path) if metrics_path.is_file() else ""
    )
    fingerprint = hashlib.sha256(fp_input.encode("utf-8")).hexdigest()

    if args.verify_local:
        embed_backend = "local"
    elif args.embed_backend == "auto":
        embed_backend = "local" if args.llm_backend == "local" else "openai"
    else:
        embed_backend = args.embed_backend

    needs_openai = (not args.verify_local) and (
        args.llm_backend == "openai" or embed_backend == "openai"
    )
    if needs_openai and not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable is required for OpenAI calls.")

    client = OpenAI() if needs_openai else None
    vector_store = FaissAuditVectorStore(
        store_dir=store_dir,
        client=client,
        embed_backend=embed_backend,
        embed_model=args.embed_model,
    )
    vector_store.build_or_load(
        chunks=chunks, fingerprint=fingerprint, force_rebuild=args.rebuild_index
    )
    print(f"Vector store ready ({embed_backend}): {len(chunks)} chunks indexed in {store_dir}.")

    toolkit = AuditToolkit(coco_json_path=coco_path, metrics_log_path=metrics_path)

    if args.verify_local:
        out_lines: List[str] = []
        for idx, q in enumerate(DEMO_QUERIES, start=1):
            hits = vector_store.retrieve(q, top_k=4)
            out_lines.append("=" * 80)
            out_lines.append(f"LOCAL VERIFICATION QUERY {idx}: {q}")
            out_lines.append(
                "TOP RETRIEVED CHUNKS: "
                + json.dumps([{"chunk_id": c["chunk_id"], "score": round(s, 4)} for s, c in hits])
            )
            if idx == 1:
                bbox_audit = toolkit.compute_bbox_area_audit()
                smallest_img_id = (
                    bbox_audit["smallest_examples"][0]["image_id"]
                    if bbox_audit["smallest_examples"]
                    else 1
                )
                img_inspect = toolkit.inspect_image_annotations(image_id=smallest_img_id)
                out_lines.append("TOOL compute_bbox_area_audit:")
                out_lines.append(json.dumps(bbox_audit, indent=2))
                out_lines.append(f"TOOL inspect_image_annotations(image_id={smallest_img_id}):")
                out_lines.append(json.dumps(img_inspect, indent=2))
            elif idx == 2:
                imb = toolkit.analyze_class_imbalance()
                out_lines.append("TOOL analyze_class_imbalance:")
                out_lines.append(json.dumps(imb, indent=2))
            else:
                tr_diag = toolkit.analyze_training_metrics()
                out_lines.append("TOOL analyze_training_metrics:")
                out_lines.append(json.dumps(tr_diag, indent=2))
        report = "\n".join(out_lines)
        print(report)
        Path("outputs/local_audit_verification.txt").write_text(report, encoding="utf-8")
        return

    local_backend = (
        LocalTransformersChatBackend(model_id=args.local_model)
        if args.llm_backend == "local"
        else None
    )
    auditor = AgenticDataAuditor(
        vector_store=vector_store,
        toolkit=toolkit,
        llm_backend=args.llm_backend,
        client=client,
        chat_model=args.chat_model,
        local_backend=local_backend,
    )

    if args.demo:
        log_lines: List[str] = []
        for idx, q in enumerate(DEMO_QUERIES, start=1):
            result = auditor.ask(q)
            block = [
                "=" * 80,
                f"DEMO QUERY {idx}: {result['query']}",
                f"RETRIEVED CHUNKS: {result['retrieved_chunks']}",
                f"TOOL CALLS EXECUTED ({len(result['tool_calls'])}):",
                json.dumps(result["tool_calls"], indent=2),
                "AUDITOR RESPONSE:",
                result["answer"],
                "",
            ]
            text = "\n".join(block)
            print(text)
            log_lines.append(text)

        out_path = Path(args.demo_log_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(log_lines), encoding="utf-8")
        print(f"Demo log saved to {out_path}")
    elif args.query:
        result = auditor.ask(args.query)
        print("Retrieved chunks:", result["retrieved_chunks"])
        print("Tool calls:", json.dumps(result["tool_calls"], indent=2))
        print("\nAuditor Answer:\n", result["answer"])
    elif args.interactive:
        print("Entering interactive auditor mode. Type 'exit' to quit.")
        while True:
            user_q = input("\nAudit Query> ").strip()
            if not user_q or user_q.lower() in {"exit", "quit"}:
                break
            result = auditor.ask(user_q)
            print(f"[Retrieved: {[c['chunk_id'] for c in result['retrieved_chunks']]}]")
            print(f"[Tools called: {[t['tool'] for t in result['tool_calls']]}]")
            print(f"\n{result['answer']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
