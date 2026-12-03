"""Phase 1: Automated Playwright image collection and zero-shot COCO annotation.

Scrapes >= 150 high-resolution circuit board images from Wikimedia Commons
using Playwright browser automation, runs zero-shot object detection with
Grounding DINO (and optional SAM segmentation mask extraction), structures the
annotations strictly in COCO JSON format, and validates schema/geometry
compliance before Phase 2 training.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import APIRequestContext, Page, sync_playwright
from tqdm import tqdm
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from dataset import validate_coco_dict

DEFAULT_CATEGORY_SOURCES: List[str] = [
    "https://commons.wikimedia.org/wiki/Category:Printed_circuit_boards",
    "https://commons.wikimedia.org/wiki/Category:Motherboards",
    "https://commons.wikimedia.org/wiki/Category:Arduino",
    "https://commons.wikimedia.org/wiki/Category:Raspberry_Pi",
    "https://commons.wikimedia.org/wiki/Category:Surface-mount_technology",
    "https://commons.wikimedia.org/wiki/Category:Integrated_circuits",
    "https://commons.wikimedia.org/wiki/Category:Microcontrollers",
    "https://commons.wikimedia.org/wiki/Category:Electronic_circuits",
    "https://commons.wikimedia.org/wiki/Category:Sound_cards",
    "https://commons.wikimedia.org/wiki/Category:Graphics_cards",
    "https://commons.wikimedia.org/wiki/Category:Network_interface_cards",
    "https://commons.wikimedia.org/wiki/Category:Printed_circuit_board_manufacturing",
]

PCB_CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "circuit board", "supercategory": "electronics"},
    {"id": 2, "name": "microchip", "supercategory": "electronics"},
    {"id": 3, "name": "capacitor", "supercategory": "electronics"},
    {"id": 4, "name": "resistor", "supercategory": "electronics"},
    {"id": 5, "name": "connector", "supercategory": "electronics"},
]

TEXT_LABELS: List[str] = [cat["name"] for cat in PCB_CATEGORIES]
NAME_TO_CATEGORY_ID: Dict[str, int] = {cat["name"]: cat["id"] for cat in PCB_CATEGORIES}

SKIP_EXTENSIONS = (".svg", ".pdf", ".tif", ".tiff", ".gif", ".webm", ".ogv", ".ogg", ".djvu")


def _thumb_to_candidate_urls(thumb_url: str) -> List[str]:
    """Derive high-resolution candidate URLs from a Wikimedia Commons thumbnail URL."""
    candidates: List[str] = []
    match = re.match(
        r"^(https?://upload\.wikimedia\.org/wikipedia/commons)/thumb/([^/]+/[^/]+/[^/]+)/\d+px-[^/]+$",
        thumb_url,
    )
    if match:
        base, rel_path = match.group(1), match.group(2)
        filename = rel_path.split("/")[-1]
        candidates.append(f"{base}/thumb/{rel_path}/1280px-{filename}")
        candidates.append(f"{base}/{rel_path}")
        candidates.append(f"{base}/thumb/{rel_path}/800px-{filename}")
    else:
        candidates.append(thumb_url)
    return candidates


def _extract_gallery_items(page: Page, base_url: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Extract candidate image entries and next-page link from a Wikimedia Category page."""
    items = page.evaluate(
        """() => {
            const results = [];
            const boxes = document.querySelectorAll('li.gallerybox');
            for (const box of boxes) {
                const img = box.querySelector('img');
                const link = box.querySelector('a.mw-file-description, a.image, .gallerytext a');
                if (img && img.src) {
                    results.push({
                        thumb_src: img.src,
                        file_href: link ? link.getAttribute('href') : ''
                    });
                }
            }
            let nextHref = null;
            const navLinks = document.querySelectorAll('#mw-category-media a');
            for (const a of navLinks) {
                if (a.textContent && a.textContent.trim().toLowerCase() === 'next page') {
                    nextHref = a.getAttribute('href');
                    break;
                }
            }
            return { results, nextHref };
        }"""
    )
    cleaned: List[Dict[str, str]] = []
    for entry in items["results"]:
        src = entry.get("thumb_src", "")
        if not src:
            continue
        href = entry.get("file_href", "")
        lower_check = (src + " " + href).lower()
        if any(ext in lower_check for ext in SKIP_EXTENSIONS):
            continue
        cleaned.append(
            {
                "thumb_src": src,
                "file_url": urljoin(base_url, href) if href else "",
            }
        )
    next_url = urljoin(base_url, items["nextHref"]) if items.get("nextHref") else None
    return cleaned, next_url


def _fetch_high_res_image(
    request_ctx: APIRequestContext,
    page: Page,
    item: Dict[str, str],
    min_width: int,
    min_height: int,
) -> Optional[Tuple[bytes, int, int, str]]:
    """Download and verify a high-resolution image using Playwright's HTTP context."""
    candidates = _thumb_to_candidate_urls(item["thumb_src"])
    for url in candidates:
        try:
            resp = request_ctx.get(url, timeout=20000)
            if resp.status == 429:
                time.sleep(2.0)
                continue
            if not resp.ok:
                continue
            raw = resp.body()
            with Image.open(io.BytesIO(raw)) as pil_img:
                w, h = pil_img.size
                if w < min_width or h < min_height:
                    continue
                rgb = pil_img.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=92)
                return buf.getvalue(), w, h, url
        except Exception:
            continue

    # Fallback: visit the File: page via Playwright and grab the original image link
    if item.get("file_url"):
        try:
            page.goto(item["file_url"], wait_until="domcontentloaded", timeout=25000)
            orig_href = page.evaluate(
                """() => {
                    const a = document.querySelector('.fullImageLink a');
                    return a ? a.href : null;
                }"""
            )
            if orig_href and not any(orig_href.lower().endswith(ext) for ext in SKIP_EXTENSIONS):
                resp = request_ctx.get(orig_href, timeout=25000)
                if resp.ok:
                    raw = resp.body()
                    with Image.open(io.BytesIO(raw)) as pil_img:
                        w, h = pil_img.size
                        if w >= min_width and h >= min_height:
                            rgb = pil_img.convert("RGB")
                            buf = io.BytesIO()
                            rgb.save(buf, format="JPEG", quality=92)
                            return buf.getvalue(), w, h, orig_href
        except Exception:
            return None
    return None


def scrape_circuit_board_images(
    images_dir: Path,
    manifest_path: Path,
    target_count: int = 160,
    min_width: int = 640,
    min_height: int = 480,
) -> List[Dict[str, Any]]:
    """Use Playwright Chromium to systematically scrape >= target_count high-res PCB images."""
    images_dir.mkdir(parents=True, exist_ok=True)

    existing_records: List[Dict[str, Any]] = []
    seen_hashes = set()
    seen_urls = set()
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as fh:
            existing_records = json.load(fh)
        for rec in existing_records:
            p = images_dir / rec["file_name"]
            if p.is_file():
                seen_hashes.add(rec["sha256"])
                seen_urls.add(rec["source_url"])

    records = [rec for rec in existing_records if (images_dir / rec["file_name"]).is_file()]
    if len(records) >= target_count:
        print(f"Found {len(records)} existing verified images (>= {target_count}); skipping scrape.")
        return records[:target_count]

    print(f"Starting Playwright scraper (target={target_count}, min_res={min_width}x{min_height})...")
    next_idx = len(records) + 1

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "AugleAI-Research-Scraper/1.0 "
                "(Educational CV pipeline; https://commons.wikimedia.org)"
            ),
            viewport={"width": 1280, "height": 900},
        )
        browse_page = context.new_page()
        detail_page = context.new_page()

        pbar = tqdm(total=target_count, initial=len(records), desc="Scraping PCB images")

        for category_url in DEFAULT_CATEGORY_SOURCES:
            if len(records) >= target_count:
                break
            current_url: Optional[str] = category_url
            pages_in_cat = 0

            while current_url and len(records) < target_count and pages_in_cat < 5:
                pages_in_cat += 1
                try:
                    browse_page.goto(current_url, wait_until="domcontentloaded", timeout=30000)
                    browse_page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    browse_page.wait_for_timeout(300)
                except Exception as exc:
                    print(f"[WARN] Failed to open {current_url}: {exc}")
                    break

                items, next_url = _extract_gallery_items(browse_page, current_url)
                for item in items:
                    if len(records) >= target_count:
                        break
                    if item["thumb_src"] in seen_urls:
                        continue
                    seen_urls.add(item["thumb_src"])

                    fetched = _fetch_high_res_image(
                        request_ctx=context.request,
                        page=detail_page,
                        item=item,
                        min_width=min_width,
                        min_height=min_height,
                    )
                    if fetched is None:
                        continue

                    img_bytes, width, height, resolved_url = fetched
                    sha = hashlib.sha256(img_bytes).hexdigest()
                    if sha in seen_hashes:
                        continue
                    seen_hashes.add(sha)

                    file_name = f"pcb_{next_idx:04d}.jpg"
                    (images_dir / file_name).write_bytes(img_bytes)
                    records.append(
                        {
                            "id": next_idx,
                            "file_name": file_name,
                            "width": width,
                            "height": height,
                            "source_url": resolved_url,
                            "sha256": sha,
                            "captured_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    next_idx += 1
                    pbar.update(1)
                    time.sleep(0.05)

                current_url = next_url

        pbar.close()
        context.close()
        browser.close()

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    if len(records) < 150:
        raise RuntimeError(
            f"Scraped only {len(records)} images, below minimum required 150 images."
        )
    print(f"Scraped and verified {len(records)} high-resolution circuit board images.")
    return records


def _map_label_to_category_id(raw_label: str) -> Optional[int]:
    """Map Grounding DINO text label string to a canonical COCO category_id."""
    lbl = raw_label.strip().lower()
    if lbl in NAME_TO_CATEGORY_ID:
        return NAME_TO_CATEGORY_ID[lbl]
    for name, cid in NAME_TO_CATEGORY_ID.items():
        if name in lbl or lbl in name:
            return cid
    return None


def _mask_to_coco_polygons(binary_mask: np.ndarray, min_area: float = 16.0) -> List[List[float]]:
    """Extract COCO polygon coordinate lists from a binary (H, W) uint8 mask."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        epsilon = 0.004 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) >= 3:
            poly = approx.reshape(-1).astype(float).tolist()
            if len(poly) >= 6:
                polygons.append([round(v, 2) for v in poly])
    return polygons


def _clip_and_validate_bbox(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int, min_side: float = 4.0
) -> Optional[List[float]]:
    """Clip [x1, y1, x2, y2] to image bounds and return COCO [x, y, w, h] if valid."""
    cx1 = max(0.0, min(float(img_w), x1))
    cy1 = max(0.0, min(float(img_h), y1))
    cx2 = max(cx1, min(float(img_w), x2))
    cy2 = max(cy1, min(float(img_h), y2))
    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw < min_side or bh < min_side:
        return None
    return [round(cx1, 2), round(cy1, 2), round(bw, 2), round(bh, 2)]


def annotate_images_zero_shot(
    records: List[Dict[str, Any]],
    images_dir: Path,
    output_json_path: Path,
    dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
    sam_model_id: str = "facebook/sam-vit-base",
    use_sam: bool = False,
    sam_max_images: int = 0,
    box_threshold: float = 0.28,
    text_threshold: float = 0.25,
    max_side_infer: int = 800,
) -> Dict[str, Any]:
    """Run Grounding DINO (+ optional SAM) to build and validate COCO JSON annotations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Grounding DINO model '{dino_model_id}' on {device}...")
    dino_processor = AutoProcessor.from_pretrained(dino_model_id)
    dino_processor.image_processor.size = {
        "shortest_edge": min(448, max_side_infer),
        "longest_edge": max_side_infer,
    }
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_model_id).to(device)
    dino_model.eval()

    sam_processor = None
    sam_model = None
    if use_sam:
        print(f"Loading SAM model '{sam_model_id}' on {device}...")
        sam_processor = SamProcessor.from_pretrained(sam_model_id)
        sam_model = SamModel.from_pretrained(sam_model_id).to(device)
        sam_model.eval()

    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []
    ann_id = 1

    for img_idx, rec in enumerate(tqdm(records, desc="Auto-labeling with Grounding DINO")):
        img_path = images_dir / rec["file_name"]
        with Image.open(img_path) as pil_raw:
            pil_img = pil_raw.convert("RGB")
            orig_w, orig_h = pil_img.size

        coco_images.append(
            {
                "id": int(rec["id"]),
                "width": orig_w,
                "height": orig_h,
                "file_name": rec["file_name"],
                "license": 1,
                "coco_url": rec.get("source_url", ""),
                "date_captured": rec.get("captured_at", ""),
            }
        )

        scale = min(1.0, max_side_infer / float(max(orig_w, orig_h)))
        if scale < 1.0:
            infer_w = max(1, int(round(orig_w * scale)))
            infer_h = max(1, int(round(orig_h * scale)))
            infer_img = pil_img.resize((infer_w, infer_h), Image.Resampling.BILINEAR)
        else:
            infer_w, infer_h = orig_w, orig_h
            infer_img = pil_img

        inputs = dino_processor(
            images=infer_img,
            text=[TEXT_LABELS],
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            outputs = dino_model(**inputs)

        results = dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(infer_h, infer_w)],
        )[0]

        sx = orig_w / float(infer_w)
        sy = orig_h / float(infer_h)

        boxes_xyxy_orig: List[List[float]] = []
        cat_ids: List[int] = []
        raw_labels = results.get("text_labels", results.get("labels", []))

        for box_t, lbl in zip(results["boxes"], raw_labels):
            cid = _map_label_to_category_id(str(lbl))
            if cid is None:
                continue
            bx1, by1, bx2, by2 = box_t.tolist()
            ox1, oy1, ox2, oy2 = bx1 * sx, by1 * sy, bx2 * sx, by2 * sy
            coco_box = _clip_and_validate_bbox(ox1, oy1, ox2, oy2, orig_w, orig_h)
            if coco_box is None:
                continue
            boxes_xyxy_orig.append(
                [coco_box[0], coco_box[1], coco_box[0] + coco_box[2], coco_box[1] + coco_box[3]]
            )
            cat_ids.append(cid)

        # Optional SAM mask generation for detected boxes
        sam_polygons_per_box: List[Tuple[List[List[float]], Optional[float]]] = [
            ([], None) for _ in boxes_xyxy_orig
        ]
        run_sam_here = (
            use_sam
            and sam_processor is not None
            and sam_model is not None
            and len(boxes_xyxy_orig) > 0
            and (sam_max_images <= 0 or img_idx < sam_max_images)
        )
        if run_sam_here:
            sam_boxes = [
                [
                    [b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy]
                    for b in boxes_xyxy_orig
                ]
            ]
            sam_inputs = sam_processor(
                infer_img, input_boxes=sam_boxes, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                sam_outputs = sam_model(**sam_inputs, multimask_output=False)
            masks = sam_processor.image_processor.post_process_masks(
                sam_outputs.pred_masks.cpu(),
                sam_inputs["original_sizes"].cpu(),
                sam_inputs["reshaped_input_sizes"].cpu(),
            )[0]
            for m_idx in range(len(boxes_xyxy_orig)):
                mask_small = masks[m_idx, 0].numpy().astype(np.uint8)
                mask_full = cv2.resize(
                    mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                polys = _mask_to_coco_polygons(mask_full)
                m_area = float(mask_full.sum())
                if polys and m_area > 0.0:
                    sam_polygons_per_box[m_idx] = (polys, m_area)

        for (x1, y1, x2, y2), cid, (polys, m_area) in zip(
            boxes_xyxy_orig, cat_ids, sam_polygons_per_box
        ):
            bw = round(x2 - x1, 2)
            bh = round(y2 - y1, 2)
            area = round(m_area if m_area is not None else (bw * bh), 2)
            if area <= 0.0 or bw <= 0.0 or bh <= 0.0:
                continue
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": int(rec["id"]),
                    "category_id": cid,
                    "segmentation": polys,
                    "area": area,
                    "bbox": [round(x1, 2), round(y1, 2), bw, bh],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_data: Dict[str, Any] = {
        "info": {
            "description": "Circuit Board (PCB) Auto-Labeled Dataset (Grounding DINO + Optional SAM)",
            "url": "https://commons.wikimedia.org",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI Intern Pipeline",
            "date_created": datetime.now(timezone.utc).strftime("%Y/%m/%d"),
        },
        "licenses": [
            {
                "id": 1,
                "name": "Wikimedia Commons Open Licenses (CC-BY / CC-BY-SA / Public Domain)",
                "url": "https://commons.wikimedia.org/wiki/Commons:Licensing",
            }
        ],
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": PCB_CATEGORIES,
    }

    summary = validate_coco_dict(coco_data, images_dir=images_dir, strict_bounds=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as fh:
        json.dump(coco_data, fh, indent=2)

    print(
        f"COCO JSON saved & validated at {output_json_path}: "
        f"{summary['num_images']} images, {summary['num_annotations']} annotations, "
        f"{summary['num_categories']} categories."
    )
    return coco_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape >=150 high-res circuit board images with Playwright and auto-annotate to COCO JSON."
    )
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--target-count", type=int, default=160)
    parser.add_argument("--min-width", type=int, default=640)
    parser.add_argument("--min-height", type=int, default=480)
    parser.add_argument("--dino-model", type=str, default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam-model", type=str, default="facebook/sam-vit-base")
    parser.add_argument("--use-sam", action="store_true", help="Generate SAM polygon masks.")
    parser.add_argument(
        "--sam-max-images",
        type=int,
        default=0,
        help="Optional limit on number of images to run SAM on (0 = all images).",
    )
    parser.add_argument("--box-threshold", type=float, default=0.28)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    images_dir = out_dir / "images"
    manifest_path = out_dir / "scrape_manifest.json"
    coco_json_path = out_dir / "annotations.json"

    if args.skip_scrape:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found for --skip-scrape: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
    else:
        records = scrape_circuit_board_images(
            images_dir=images_dir,
            manifest_path=manifest_path,
            target_count=max(150, args.target_count),
            min_width=args.min_width,
            min_height=args.min_height,
        )

    annotate_images_zero_shot(
        records=records,
        images_dir=images_dir,
        output_json_path=coco_json_path,
        dino_model_id=args.dino_model,
        sam_model_id=args.sam_model,
        use_sam=args.use_sam,
        sam_max_images=args.sam_max_images,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        max_side_infer=args.max_side,
    )


if __name__ == "__main__":
    main()
