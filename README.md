<div align="center">

# Carspect

### Know which side of the car every damage is on.

*The viewpoint engine for AI-powered vehicle damage inspection — from a single photo to "dent on the **rear-left** panel" in ~60 ms, fully on-device.*

<br>

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TFLite-Edge_Ready-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-opset_13-005CED?style=for-the-badge&logo=onnx&logoColor=white)

![Accuracy](https://img.shields.io/badge/Accuracy-88.0%25-2ea44f?style=flat-square)
![Macro F1](https://img.shields.io/badge/Macro_F1-0.87-2ea44f?style=flat-square)
![Model size](https://img.shields.io/badge/Model-2.4_MB-blue?style=flat-square)
![Speed](https://img.shields.io/badge/CPU-14.3_FPS-blue?style=flat-square)

[Why Carspect](#why-carspect) •
[Quick Start](#quick-start) •
[How It Works](#how-it-works) •
[Results](#results) •
[Reproduce](#reproduce-from-scratch)

</div>

---

## Why Carspect

A damage detector can tell you *there is a scratch*. An insurer, a rental desk, or a used-car buyer needs to know ***where*** — front bumper or rear bumper? Left door or right door?

Carspect answers that by classifying the camera viewpoint of every inspection photo into one of six classes:

<div align="center">

| `front` | `frontleft` | `frontright` | `rear` | `rearleft` | `rearright` |
| :---: | :---: | :---: | :---: | :---: | :---: |

</div>

Combine that with any damage detector and every scratch, dent, and crack lands on the correct side of the vehicle — automatically, on a phone, in real time.

### Highlights

- **No viewpoint labels needed** — labels are derived automatically from part-level polygon annotations using area geometry.
- **Self-healing labels** — a trained model audits its own training data and fixes boundary mistakes.
- **Mirror-aware augmentation** — horizontal flips also flip the label (`frontleft` ↔ `frontright`), doubling useful data without corrupting it.
- **Built for the edge** — MobileNetV2 → ONNX → TFLite, down to **2.4 MB**.
- **Honest predictions** — low-confidence images come back as `unknown` instead of a confident wrong answer.

---

## Quick Start

```bash
git clone https://github.com/Got950/Carspect-.git
cd Carspect-
pip install tensorflow numpy pandas

python test_predict.py --test_dir path/to/car_photos
```

Example output (illustrative):

```text
image_name                     prediction   confidence
IMG_20200219_170506.jpeg       front        0.9731
IMG_20200219_170530.jpeg       frontleft    0.8842
IMG_20200219_170547.jpeg       rear         0.9518
```

| Flag | Default | What it does |
| --- | --- | --- |
| `--model` | `output/model_quantized.tflite` | TFLite model to run |
| `--threshold` | `0.5` | Below this confidence, the prediction is `unknown` |
| `--output_csv` | `predictions.csv` | Where results are saved |

---

## How It Works

```mermaid
flowchart LR
    A["Car photos +<br/>part polygons"] --> B["Area-based<br/>label derivation"]
    B --> C["Model-assisted<br/>label cleaning"]
    C --> D["MobileNetV2<br/>two-phase training"]
    D --> E["ONNX → TFLite<br/>float32 + quantized"]
    E --> F["On-device<br/>viewpoint + confidence"]
    F --> G["Damage mapped to<br/>the right side"]
```

<details>
<summary><b>1. Turning part polygons into viewpoint labels</b> — <code>data_preparation.py</code></summary>
<br>

The dataset has 61 vehicles (~3,900 images) annotated with **part polygons** (bonnet, rear bumper, left fender, ...) but **no viewpoint labels**.

Counting visible parts isn't enough — a tiny scratch on the rear bumper shouldn't make a photo "rear" when 80% of the frame is the left side. So Carspect computes each polygon's **area** with the shoelace formula and groups parts:

| Group | Parts |
| --- | --- |
| Front | bonnet, front bumper, front windshield, headlamps |
| Rear | tailgate, rear bumper, rear windshield, taillamps |
| Left | left doors, left fender, left mirror |
| Right | right doors, right fender, right mirror |

- Sides cover **< 10%** of the visible area → pure `front` or `rear`
- Otherwise → dominant end + dominant side, e.g. front + left = `frontleft`

Result: **3,828 labels**. 90 genuinely ambiguous images (e.g. dead-on side views) are set aside in `unlabeled_images.csv`.

</details>

<details>
<summary><b>2. Letting the model fix its own labels</b> — <code>clean_labels.py</code></summary>
<br>

Heuristics make mistakes at class boundaries. After an initial training run, the model reviews every label: when it is **> 90% confident** in a different but **adjacent** class, the label is corrected. Opposite flips (front ↔ rear) are never allowed — those are annotation errors, not ambiguity.

**19 labels fixed → +1.0% accuracy.**

</details>

<details>
<summary><b>3. Training</b> — <code>train.py</code></summary>
<br>

**Backbone:** MobileNetV2 (ImageNet), 2.2M params, TFLite-friendly (no squeeze-excite, no swish)
**Head:** GlobalAvgPool → BatchNorm → Dropout(0.3) → Dense(6)
**Input:** 288×288 — the extra resolution is what separates `front` from `frontleft`

| Phase | What trains | Epochs | LR | Extras |
| --- | --- | --- | --- | --- |
| 1 | Head only | 12 | 1e-3 | Cosine decay, 2-epoch warmup |
| 2 | Top 7 backbone blocks + head | 20 | 5e-5 | Mixup (α = 0.2) |

AdamW · label smoothing 0.1 · gradient clipping 1.0 · class weights · early stopping

**Augmentation:** rotation ±10°, color jitter, affine scale 0.9–1.1×, and the **mirror-aware flip** that swaps left/right labels.

**Split:** by vehicle, not by image (53 train / 8 val vehicles) — so the model can't cheat by memorising a car's color or background.

</details>

<details>
<summary><b>4. Shipping to the edge</b> — <code>convert_to_tflite.py</code></summary>
<br>

**PyTorch → ONNX (opset 13) → TF SavedModel (onnx2tf) → TFLite**

| Model | Size | Mean latency (x86 CPU) |
| --- | --- | --- |
| `model_float32.tflite` | 8.49 MB | 70 ms (14.3 FPS) |
| `model_quantized.tflite` | **2.40 MB** (-72%) | built for mobile NPU / NNAPI |

> Dynamic-range quantization shrinks the model but isn't faster on desktop x86 — it shines on phone accelerators.

</details>

---

## Results

<div align="center">

| Metric | Score |
| :--- | :---: |
| Validation accuracy | **86.2%** |
| With test-time augmentation | **88.0%** |
| Macro F1 | **0.87** |

</div>

<table>
<tr>
<td width="50%"><img src="output/confusion_matrix.png" alt="Confusion matrix"></td>
<td width="50%"><img src="output/training_curves.png" alt="Training curves"></td>
</tr>
<tr>
<td align="center"><b>Confusion matrix</b></td>
<td align="center"><b>Training curves</b></td>
</tr>
</table>

| Class | Precision | Recall | F1 |
| --- | :---: | :---: | :---: |
| front | 0.93 | 0.90 | **0.91** |
| frontleft | 0.79 | 0.90 | 0.84 |
| frontright | 0.88 | 0.88 | 0.88 |
| rear | 0.85 | 0.91 | 0.88 |
| rearleft | 0.91 | 0.80 | 0.85 |
| rearright | 0.87 | 0.89 | 0.88 |

**Mistakes are almost always between neighbours** (e.g. `frontleft` ↔ `front`). Opposite views are nearly never confused — only **4 front ↔ rear errors** in 791 validation images.

### What the model looks at

Grad-CAM shows it focuses on exactly the right evidence: bumpers for front vs rear, doors and fenders for left vs right, and lamp angles for diagonal views.

<div align="center">
<img src="output/gradcam/gradcam_grid.png" alt="Grad-CAM attention maps" width="90%">
</div>

### What moved the needle

| Change | Accuracy |
| --- | :---: |
| Baseline (224px, heuristic labels) | 85.2% |
| + Model-assisted label cleaning | +1.0% |
| + 288×288 input | +1.0% |
| + Mixup in phase 2 | +0.5% |
| + Test-time augmentation | +0.3% |
| **Final** | **88.0%** |

<details>
<summary><b>What didn't work</b></summary>
<br>

- **Deeper head** (1280 → 256 → 6): more params, no gain
- **Heavy augmentation** (perspective, random erasing, strong jitter): 85.6% → 83.8%
- **Label smoothing 0.05 vs 0.1:** no difference
- **Dropout 0.4 vs 0.3:** slightly worse

</details>

---

## Reproduce from Scratch

The raw dataset isn't included. Place the vehicle folders (images + `via_region_data.json`) in the repo root, then:

```bash
pip install -r requirements.txt

python data_preparation.py                        # polygons  -> labels.csv
python clean_labels.py                            # labels    -> labels_cleaned.csv
python train.py --labels_csv labels_cleaned.csv   # ~14 min on an RTX 4060
python convert_to_tflite.py                       # ONNX      -> TFLite

python gradcam.py --image_dir <path>              # attention maps
python error_analysis.py                          # where it goes wrong
python benchmark.py                               # latency / FPS
```

<details>
<summary><b>Project structure</b></summary>

```text
Carspect/
├── data_preparation.py     polygon annotations -> viewpoint labels
├── clean_labels.py         model-assisted label correction
├── train.py                two-phase MobileNetV2 training + ONNX export
├── convert_to_tflite.py    ONNX -> TFLite (float32 + quantized)
├── test_predict.py         inference on a folder of images
├── gradcam.py              attention visualisations
├── error_analysis.py       misclassification breakdown
├── benchmark.py            latency benchmark
├── labels.csv              3,828 derived labels
├── labels_cleaned.csv      labels after 19 corrections
├── unlabeled_images.csv    90 ambiguous images
└── output/                 models, plots, reports, Grad-CAM, error grids
```

</details>

---

## Roadmap

- [ ] Plug in a damage detector and output per-panel damage reports
- [ ] Full-integer quantization with calibration data for NPU speed-ups
- [ ] Knowledge distillation from a larger teacher model
- [ ] Small multi-seed ensemble for the tricky adjacent views

<div align="center">
<br>

Built as part of the ClearQuote CV Engineer assignment.

</div>
