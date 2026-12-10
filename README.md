# DentDetective

**Know which side of the car every damage is on.** DentDetective is the viewpoint stage of an AI vehicle damage inspection pipeline. It predicts the camera viewpoint of a car photo — **front, frontleft, frontright, rear, rearleft, rearright** — so damages detected in the image (scratches, dents, cracks) can be mapped to the correct side and panel of the vehicle. The model is a MobileNetV2 exported to TFLite, so it runs on-device during a phone-based inspection.

Built for the ClearQuote CV Engineer assignment.

| Metric | Value |
| --- | --- |
| Validation accuracy | 86.2% (88.0% with TTA) |
| Macro F1 | 0.87 |
| Float32 TFLite | 8.49 MB, ~70 ms / image on CPU (14.3 FPS) |
| Quantized TFLite | 2.40 MB |

![Training curves](output/training_curves.png)

## Problem

The dataset contains car images with VIA (VGG Image Annotator) polygon annotations at the part level (e.g. `left_fender`, `rear_bumper`, `bonnet`). There are **no direct viewpoint labels** — so the first step is deriving the viewpoint from which parts are visible and how big they are.

## Quick Start (inference)

```bash
pip install tensorflow numpy pandas
python test_predict.py --test_dir <path_to_test_images>
```

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | `output/model_quantized.tflite` | TFLite model path |
| `--threshold` | `0.5` | Below this confidence the prediction is `unknown` |
| `--output_csv` | `predictions.csv` | Where to save results |

Output is a CSV with columns `image_name, prediction, confidence` (also returned as a pandas DataFrame when called from Python).

## Full Reproduction (training from scratch)

The raw dataset is not included in this repository. Place the 61 vehicle folders (each with images and a `via_region_data.json`) in the repo root, then:

```bash
pip install -r requirements.txt

python data_preparation.py                         # parse annotations -> labels.csv
python clean_labels.py                             # fix noisy labels -> labels_cleaned.csv
python train.py --labels_csv labels_cleaned.csv    # train model (~12 min on GPU)
python convert_to_tflite.py                        # export to TFLite

# analysis (optional)
python gradcam.py --image_dir <path>               # attention visualizations
python error_analysis.py                           # misclassification breakdown
python benchmark.py                                # inference speed test
```

## Data Exploration

The dataset has 61 folders, each containing images of a single vehicle along with a `via_region_data.json` file. About 3,900 images are annotated. Parts are named via an `identity` field:

- **Front-facing:** bonnet, frontbumper, frontws, leftheadlamp, rightheadlamp
- **Rear-facing:** tailgate, rearbumper, rearws, lefttaillamp, righttaillamp
- **Left side:** leftfrontdoor, leftreardoor, leftfender, leftorvm
- **Right side:** rightfrontdoor, rightreardoor, rightfender, rightorvm

Neutral parts (roof, alloywheel, tyre) and damage annotations (scratch, cracked, bumperdent) carry no viewpoint information. Annotation inconsistencies (mixed casing, `partial_` prefixes, rare one-off parts) are normalized during preprocessing.

Class distribution after labeling:

| Class | Count | Share |
| --- | --- | --- |
| front | 1065 | 27.8% |
| rearleft | 638 | 16.7% |
| rearright | 644 | 16.8% |
| rear | 522 | 13.6% |
| frontleft | 494 | 12.9% |
| frontright | 465 | 12.1% |

90 images (~2.3%) were too ambiguous to label and were excluded (`unlabeled_images.csv`).

## Approach

### 1. Label derivation (`data_preparation.py`)

Counting visible parts isn't enough — a tiny scratch on the rear bumper shouldn't make an image "rear" if 80% of the visible car is the left side panel. Instead, the polygon area of each part is computed with the shoelace formula, parts are grouped into front/rear/left/right, and the area ratios determine the viewpoint:

- If side parts make up <10% of the total area → pure **front** or **rear**, whichever end has more area.
- Otherwise → diagonal view combining the dominant end and dominant side (e.g. front + left = `frontleft`).

This produced 3,828 usable labels.

### 2. Label cleaning (`clean_labels.py`)

After training an initial model, it was used to review all labels: if the model was >90% confident in a different but *adjacent* class (e.g. front ↔ frontleft), the label was corrected. 19 labels were fixed. Opposite flips (front ↔ rear) were never allowed — those would be annotation errors, not boundary ambiguity.

### 3. Training (`train.py`)

**Model:** MobileNetV2 pretrained on ImageNet (2.2M params, TFLite-friendly: no squeeze-excite, no swish). Custom head: GlobalAvgPool → BatchNorm → Dropout(0.3) → Dense(6). Input is 288×288 — the extra resolution over 224 helps distinguish front vs frontleft. EfficientNet-B0 and ResNet-18 were considered; MobileNetV2 gave the best accuracy-to-size ratio.

**Two-phase training:**

- **Phase 1 — head only** (12 epochs, lr=1e-3): backbone frozen; cosine decay with a 2-epoch linear warmup.
- **Phase 2 — fine-tuning** (20 epochs, lr=5e-5): top 7 backbone blocks unfrozen; Mixup (alpha=0.2) enabled.

**Other details:** AdamW (weight decay 1e-4), label smoothing 0.1, gradient clipping at 1.0, class weights for imbalance, early stopping (patience 6 / 7), batch size 32.

**Augmentation:** rotation (±10°), color jitter, affine scaling (0.9–1.1×), and a **domain-aware horizontal flip** that also swaps the label (frontleft ↔ frontright, rearleft ↔ rearright) — standard flipping would corrupt the labels.

**Data split:** folder-level 80/20 (3,037 train / 791 val across 53 / 8 folders). All images in a folder show the same vehicle, so a random split would leak vehicle-specific features into validation.

### 4. TFLite conversion (`convert_to_tflite.py`)

PyTorch → ONNX (opset 13) → TF SavedModel (via `onnx2tf`) → TFLite. `onnx-tf` failed on `Unsqueeze` ops; `onnx2tf` handled them cleanly. Produces:

- `model_float32.tflite` (8.49 MB) — full precision
- `model_quantized.tflite` (2.40 MB) — dynamic range quantization, 72% smaller

### 5. Inference (`test_predict.py`)

Loads the TFLite model, applies ImageNet normalization, runs inference, and applies softmax. Predictions below the confidence threshold are reported as `unknown` rather than forcing a low-confidence guess.

## Results

Test-time augmentation (averaging the original and the label-remapped horizontal flip) gives a free ~1.8% boost.

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| front | 0.93 | 0.90 | 0.91 | 252 |
| frontleft | 0.79 | 0.90 | 0.84 | 125 |
| frontright | 0.88 | 0.88 | 0.88 | 94 |
| rear | 0.85 | 0.91 | 0.88 | 101 |
| rearleft | 0.91 | 0.80 | 0.85 | 131 |
| rearright | 0.87 | 0.89 | 0.88 | 88 |
| **macro avg** | **0.87** | **0.88** | **0.87** | **791** |

![Confusion matrix](output/confusion_matrix.png)

Most confusion is between adjacent viewpoints (frontleft ↔ front, rearleft ↔ frontleft); opposite views are almost never confused (only 4 front ↔ rear errors).

**Speed (CPU, 288×288):** float32 runs at 70 ms mean / 61 ms median (14.3 FPS). The quantized model is smaller but not faster on x86 (667 ms mean) — dynamic range quantization targets mobile NPU/DSP accelerators, where it would be significantly faster.

### Accuracy progression

| Change | Accuracy |
| --- | --- |
| Baseline (224px, heuristic labels) | 85.2% |
| + Confidence-based label cleaning (19 fixes) | +1.0% |
| + 288×288 input resolution | +1.0% |
| + Mixup in Phase 2 | +0.5% |
| + Test-time augmentation | +0.3% |
| **Final** | **88.0%** |

### What didn't work

- **Deeper head** (1280 → 256 → 6): no accuracy gain, just more parameters.
- **Aggressive augmentation** (RandomPerspective, RandomErasing, heavy ColorJitter): dropped accuracy from 85.6% to 83.8% — too much noise for ~3,000 training images.
- **Label smoothing 0.05 vs 0.1:** about the same; kept 0.1 since viewpoint boundaries are genuinely fuzzy.
- **Dropout 0.4 vs 0.3:** slightly worse.

## Error Analysis

99 misclassifications out of 791 validation images. Top confusion pairs:

| True → Predicted | Errors |
| --- | --- |
| rearleft → frontleft | 14 |
| frontright → front | 12 |
| frontleft → front | 11 |
| front → frontleft | 9 |
| rear → rearleft | 7 |

These are borderline cases where even human annotators might disagree. Grad-CAM visualizations (`output/gradcam/`) confirm the model attends to the right regions: bumpers for front/rear, door panels and fenders for left/right, and headlamp/taillamp angles for diagonal views.

![Grad-CAM grid](output/gradcam/gradcam_grid.png)

## Project Structure

```
├── data_preparation.py     # VIA annotations -> viewpoint labels (labels.csv)
├── clean_labels.py         # model-assisted label correction (labels_cleaned.csv)
├── train.py                # PyTorch two-phase training, ONNX export, plots
├── convert_to_tflite.py    # ONNX -> TF SavedModel -> TFLite (float32 + quantized)
├── test_predict.py         # TFLite inference on a folder of images
├── gradcam.py              # Grad-CAM attention maps
├── error_analysis.py       # misclassification breakdown and visualizations
├── benchmark.py            # TFLite latency / FPS benchmark
├── labels.csv              # 3,828 heuristic viewpoint labels
├── labels_cleaned.csv      # labels with 19 corrections
├── unlabeled_images.csv    # 90 ambiguous images
├── requirements.txt
└── output/
    ├── best_model.pth            # best PyTorch checkpoint
    ├── model.onnx                # ONNX export (opset 13)
    ├── model_float32.tflite      # full-precision TFLite
    ├── model_quantized.tflite    # dynamic-range quantized TFLite
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── classification_report.txt
    ├── benchmark_report.txt
    ├── gradcam/
    └── error_analysis/
```

## Environment

- **Inference:** Python 3.8+, tensorflow, numpy, pandas (CPU is fine)
- **Training:** Python 3.8+, PyTorch 2.1.2 + CUDA 12.1, NVIDIA RTX 4060 (8 GB); ~14 minutes for 32 epochs

## Limitations and Future Work

- **Label quality** is the biggest bottleneck. ~2.3% of images are genuinely ambiguous and some remaining labels are likely noisy; human-annotated viewpoint labels would likely push accuracy past 90%.
- **Adjacent viewpoint confusion** is partly inherent — there's no hard boundary between "front" and "frontleft".
- **Quantization:** full integer quantization with a calibration dataset would give both size and speed benefits on NPU hardware.
- Other ideas: knowledge distillation from a larger model, multi-scale feature fusion, or a small ensemble trained with different seeds.
