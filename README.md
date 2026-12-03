# Automated Curation, Vision Training & LLM Data Auditing

End-to-end AI/ML engineering pipeline for **Printed Circuit Board (PCB)** image curation, zero-shot COCO annotation, scratch-built PyTorch multi-scale CNN object detection, and Agentic RAG dataset & training diagnostics.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [collect_and_annotate.py](collect_and_annotate.py) | Playwright Chromium scraper (`>=150` high-resolution circuit board images) and zero-shot Grounding DINO (+ optional SAM) annotator with strict COCO JSON validation. |
| [dataset.py](dataset.py) | Scratch-built PyTorch `Dataset` & `DataLoader` (`CircuitBoardCocoDataset`), COCO JSON schema/bounds validator, and synchronized OpenCV letterbox/affine preprocessing pipeline. |
| [train.py](train.py) | Scratch-built `PCBResidualFPNDetector` CNN (`2,496,682` params), custom GIoU + Focal + Label-Smoothed Cross-Entropy loss, manual training loop, `CosineAnnealingLR`, `EarlyStopping`, and TensorBoard tracking. |
| [llm_auditor.py](llm_auditor.py) | RAG + OpenAI Function-Calling Data Auditor indexing COCO JSON and `training_metrics.log` in FAISS (`IndexFlatIP`) with 4 custom Python audit tools (`--demo`, `--query`, `--interactive`, `--verify-local`). |
| [requirements.txt](requirements.txt) | Exact `==` pinned versions of every Python dependency. |
| [README.md](README.md) | Setup guide, mathematical & architectural justification, and logged end-to-end demo outputs. |

---

## 1. Setup Guide

### Prerequisites
- Python `3.13`
- An `OPENAI_API_KEY` environment variable (required for live OpenAI embeddings and function calling in `llm_auditor.py --demo`).

### Installation

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Install Playwright Chromium binary
playwright install chromium
```

### Running the End-to-End Pipeline

```powershell
# Phase 1: Scrape >= 150 high-res circuit board images and auto-label to COCO JSON
python collect_and_annotate.py --target-count 155 --max-side 640
# Optional: enable SAM polygon segmentation masks
# python collect_and_annotate.py --skip-scrape --use-sam

# Verify OpenCV geometric transformations and DataLoader alignment
python dataset.py

# Phase 2: Train custom Residual-SE-FPN detector from scratch with TensorBoard logging
python train.py --epochs 10 --batch-size 8 --img-size 384 --patience 5
# Inspect TensorBoard curves & epoch sample grids:
# tensorboard --logdir outputs/tensorboard

# Phase 3: Run Agentic RAG Data Auditor
# (A) Offline FAISS retrieval + Python audit tools verification:
python llm_auditor.py --verify-local

# (B) Live OpenAI RAG + multi-turn Function Calling demo (requires valid OPENAI_API_KEY):
$env:OPENAI_API_KEY = "sk-..."
python llm_auditor.py --demo
```

---

## 2. Geometric Correctness & Architectural Justification

### OpenCV Preprocessing & Coordinate Geometry (`dataset.py`)
1. **Aspect-Preserving Letterbox Resize (`resize_with_letterbox`)**:
   - Scales `(H_0, W_0)` by $s = \min(W_t / W_0, H_t / H_0)$ using integer rounded dimensions `new_w, new_h`, computing exact effective factors `scale_x = new_w / W_0`, `scale_y = new_h / H_0` to avoid sub-pixel rounding drift.
   - Images use `cv2.INTER_AREA` (downsampling) or `cv2.INTER_LINEAR` (upsampling); binary masks strictly use `cv2.INTER_NEAREST` to preserve discrete `{0, 1}` mask labels.
   - Boxes transform as $x' = x \cdot \text{scale}_x + \text{pad}_x$ and $y' = y \cdot \text{scale}_y + \text{pad}_y$.
2. **Synchronized Affine Augmentations (`build_affine_matrix`, `transform_bbox_affine`)**:
   - Composes centered scale, rotation, shear, and translation into a single homogeneous $2 \times 3$ matrix $M$:
     $$A = T_{c + (t_x, t_y)} \cdot K(\phi_x, \phi_y) \cdot R(\theta) \cdot S(s_x, s_y) \cdot T_{-c}$$
   - Masks are warped with `cv2.warpAffine(..., flags=cv2.INTER_NEAREST)` while images use `cv2.INTER_LINEAR` with `(114, 114, 114)` padding.
   - Bounding boxes transform either via tight AABB extraction from the warped segmentation mask (`mask_to_bbox_xyxy`, preventing box inflation when polygon masks are present) or by projecting all 4 corners $p' = M \cdot [x, y, 1]^T$ and clipping to `[0, W_t] x [0, H_t]`. Degenerate boxes (`< 3 px` side or `< 15%` retained area) are filtered out.

### Custom CNN Architecture (`PCBResidualFPNDetector` in `train.py`)
Built strictly from raw `torch.nn` primitives (no `torchvision.models` or pre-trained backbones):
- **Depth & Downsampling Schedule**: A 3-layer convolutional stem (`3 -> 32 -> 64`, stride 4) followed by 3 residual stages (`96 -> 160 -> 256`) yields feature maps at strides `{8, 16, 32}` (`P3, P4, P5`). Three stages provide sufficient capacity (`2,496,682` parameters) to avoid severe overfitting on a 155-image dataset while keeping CPU/GPU iteration fast.
- **Multi-Kernel Receptive Fields (`ResidualMultiKernelBlock`)**: Each block runs two parallel $3 \times 3$ branches—a standard `dilation=1` branch for fine PCB solder pads, pins, and resistor edges, and a `dilation=2` branch (effective $5 \times 5$ receptive field) for broader IC package and board boundaries—fused via $1 \times 1$ convolution and recalibrated with a **Squeeze-and-Excitation (`SEBlock`)** channel-attention gate.
- **Skip Connections & FPN Neck**: Within each block, identity or strided $1 \times 1$ projection shortcuts preserve gradient flow during training from scratch. Across scales, top-down FPN lateral projections (`fpn_channels=96`) fuse high-level semantics from `P5` back into high-resolution `P3` grids (`48x48` at `384x384`), critical for detecting small connectors/resistors alongside full circuit boards.
- **Custom Loss (`PCBDetectionLoss`)**: Assigns ground-truth boxes by pixel scale to `P3/P4/P5` and optimizes:
  1. **GIoU + Smooth-L1 Box Regression** on normalized `[0, 1]` decoded coordinates (bounded via `sigmoid` to prevent `exp()` gradient explosions).
  2. **Balanced Binary Focal Loss** (`alpha=0.75, gamma=2.0`) on objectness logits so dense background grid cells do not suppress sparse foreground object confidence.
  3. **Label-Smoothed Cross-Entropy** (`label_smoothing=0.05`) on positive class logits.

---

## 3. End-to-End Demo Run (Logged Outputs)

### Phase 1: Playwright Scraping & Grounding DINO Auto-Labeling
Command: `.\.venv\Scripts\python.exe collect_and_annotate.py --skip-scrape --max-side 640` (after initial Playwright crawl collected 155 verified high-res images into `data/images/`):
```text
Loading Grounding DINO model 'IDEA-Research/grounding-dino-tiny' on cpu...
Auto-labeling with Grounding DINO: 100%|██████████| 155/155 [13:16<00:00,  5.14s/it]
COCO JSON saved & validated at data\annotations.json: 155 images, 428 annotations, 5 categories.
```

Geometry & DataLoader verification (`python dataset.py` + `create_dataloaders`):
```text
Geometry self-test passed: letterbox and affine transforms maintain exact alignment.
Validated: {'num_images': 155, 'num_annotations': 428, 'num_categories': 5}
Train batch: torch.Size([8, 3, 384, 384]) targets: 8 sample boxes: torch.Size([1, 4]) masks: torch.Size([1, 384, 384])
```

### Phase 2: Custom CNN Training & TensorBoard Tracking
Command: `.\.venv\Scripts\python.exe -u train.py --epochs 10 --batch-size 8 --img-size 384 --patience 5`
```text
Device: cpu | Train images: 124 | Val images: 31 | Classes (5): {0: 'circuit board', 1: 'microchip', 2: 'capacitor', 3: 'resistor', 4: 'connector'}
Custom PCBResidualFPNDetector initialized with 2,496,682 parameters.
Epoch 01/10 | train_loss=8.9192 | val_loss=7.2297 | val_iou=0.000 | val_cls_acc=0.000 | lr=0.000976 | best=* (56.0s)
Epoch 02/10 | train_loss=6.3745 | val_loss=6.2165 | val_iou=0.000 | val_cls_acc=0.000 | lr=0.000905 | best=* (53.6s)
Epoch 03/10 | train_loss=5.4486 | val_loss=6.0186 | val_iou=0.297 | val_cls_acc=0.426 | lr=0.000794 | best=* (53.3s)
Epoch 04/10 | train_loss=5.2851 | val_loss=5.9912 | val_iou=0.121 | val_cls_acc=0.269 | lr=0.000655 | best=* (53.1s)
Epoch 05/10 | train_loss=5.1051 | val_loss=5.4534 | val_iou=0.342 | val_cls_acc=0.443 | lr=0.000501 | best=* (53.4s)
Epoch 06/10 | train_loss=4.9854 | val_loss=5.5730 | val_iou=0.334 | val_cls_acc=0.441 | lr=0.000346 | best=- (54.6s)
Epoch 07/10 | train_loss=4.7253 | val_loss=5.4925 | val_iou=0.372 | val_cls_acc=0.397 | lr=0.000207 | best=- (53.0s)
Epoch 08/10 | train_loss=4.6955 | val_loss=5.3567 | val_iou=0.373 | val_cls_acc=0.435 | lr=0.000096 | best=* (53.0s)
Epoch 09/10 | train_loss=4.5326 | val_loss=5.2601 | val_iou=0.398 | val_cls_acc=0.403 | lr=0.000025 | best=* (53.4s)
Epoch 10/10 | train_loss=4.5221 | val_loss=5.2496 | val_iou=0.407 | val_cls_acc=0.411 | lr=0.000001 | best=* (52.7s)
Training complete. TensorBoard logs: outputs\tensorboard | Metrics log: outputs\training_metrics.log
```

### Phase 3: Agentic RAG Data Auditor Verification
Command: `.\.venv\Scripts\python.exe llm_auditor.py --verify-local` (full output saved in `outputs/local_audit_verification.txt`):
```text
Vector store ready (local): 42 chunks indexed in outputs\vector_store.
================================================================================
LOCAL VERIFICATION QUERY 1: Scenario 1 (Bounding Box Area & Anomaly Audit)...
TOP RETRIEVED CHUNKS: [{"chunk_id": "coco_global_summary", "score": 0.7609}, {"chunk_id": "coco_category_5", "score": 0.5567}, {"chunk_id": "coco_category_4", "score": 0.5353}, {"chunk_id": "coco_category_3", "score": 0.4656}]
TOOL compute_bbox_area_audit:
  total_annotations: 428 | suspiciously_small_count: 4 (0.93%, all in 'connector')
  out_of_bounds_count: 0 | bbox_area_mismatch_count: 0
  smallest box: ann_id=420 in pcb_0151.jpg (image_id=151, area_px=7278.74, relative_area_pct=0.4766%)
TOOL inspect_image_annotations(image_id=151):
  6 annotations in pcb_0151.jpg (1320x1157), including overlapping 'circuit board'/'microchip' boxes and two 0.48% area 'connector' boxes.
================================================================================
LOCAL VERIFICATION QUERY 2: Scenario 2 (Class Imbalance Audit)...
TOP RETRIEVED CHUNKS: [{"chunk_id": "coco_category_1", "score": 0.6926}, {"chunk_id": "coco_category_5", "score": 0.5914}, {"chunk_id": "coco_category_4", "score": 0.5594}, {"chunk_id": "coco_images_61_65", "score": 0.5305}]
TOOL analyze_class_imbalance:
  imbalance_ratio_max_over_min: 10.05 (HIGH severity) | normalized_shannon_entropy: 0.7941
  Counts: circuit board=201 (46.96%), microchip=131 (30.61%), capacitor=52 (12.15%), connector=24 (5.61%), resistor=20 (4.67%)
================================================================================
LOCAL VERIFICATION QUERY 3: Scenario 3 (Dataset Health vs Training Convergence)...
TOP RETRIEVED CHUNKS: [{"chunk_id": "train_end_summary", "score": 0.8503}, {"chunk_id": "train_config", "score": 0.4746}, {"chunk_id": "train_epochs_5_8", "score": 0.3559}, {"chunk_id": "train_epochs_1_4", "score": 0.3151}]
TOOL analyze_training_metrics:
  best_epoch: 10 | val_total_loss: 5.2496 | val_mean_iou: 0.4067 | val_cls_acc: 0.411 | val_precision_50: 0.5385 | val_recall_50: 0.1628
  generalization_gap_val_minus_train: 0.7275 | stopped_early: false
```

> **Note on OpenAI API Execution:** Running `python llm_auditor.py --demo` in this environment returned `openai.AuthenticationError (401)` because the active `OPENAI_API_KEY` environment variable is a placeholder (`sk-proj-...here`). Replace it with a valid OpenAI API key and run `python llm_auditor.py --demo` to generate the full GPT-4o-mini multi-turn function-calling transcript in `outputs/auditor_demo_log.txt`.
