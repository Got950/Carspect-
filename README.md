<div align="center">

<img src="assets/banner.svg" alt="Carspect — know which side of the car every damage is on" width="100%">

<br>

<a href="#quick-start">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&duration=3000&pause=800&color=58A6FF&center=true&vCenter=true&width=720&lines=Photo+in+%E2%86%92+viewpoint+out+in+~60+ms;Scratch+on+the+rear-left%3F+Carspect+knows.;2.4+MB+model+%E2%80%A2+runs+fully+on-device;No+viewpoint+labels%3F+Derived+from+geometry." alt="Typing animation">
</a>

<br><br>

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TFLite-Edge_Ready-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-opset_13-005CED?style=for-the-badge&logo=onnx&logoColor=white)

[**Quick Start**](#quick-start) &nbsp;·&nbsp;
[**How It Works**](#how-it-works) &nbsp;·&nbsp;
[**Results**](#results) &nbsp;·&nbsp;
[**Reproduce**](#reproduce-from-scratch) &nbsp;·&nbsp;
[**Roadmap**](#roadmap)

</div>

<br>

## See it in action

<div align="center">
<img src="assets/showcase.jpg" alt="Carspect predictions on unseen validation images" width="100%">
<sub><i>Real predictions on validation vehicles the model never saw during training. Number plates are blurred in the source data.</i></sub>
</div>

<br>

## Why Carspect

A damage detector can tell you ***there is a dent***. An insurer, a rental desk or a used-car buyer needs to know ***where***: front bumper or rear bumper? Left door or right door?

Carspect is the missing piece. It classifies the camera viewpoint of every inspection photo, so each scratch, dent and crack lands on the **correct side of the vehicle**, automatically, on a phone, in real time.

<table>
<tr>
<td width="33%" valign="top">

### Labels from geometry
No viewpoint labels existed. Carspect derives them from part-polygon **areas**, not just part counts.

</td>
<td width="33%" valign="top">

### Self-healing data
A trained model audits its own labels and fixes boundary mistakes: **19 fixes, +1% accuracy**.

</td>
<td width="33%" valign="top">

### Mirror-aware training
Flipping an image also flips its label (`frontleft` ↔ `frontright`), so augmentation never lies.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### Built for the edge
MobileNetV2 → ONNX → TFLite. Down to **2.4 MB**, ~60 ms per image on CPU.

</td>
<td width="33%" valign="top">

### Honest by design
Low-confidence photos come back as `unknown` instead of a confident wrong answer.

</td>
<td width="33%" valign="top">

### No data leakage
Train/val split **by vehicle**, so the model can't cheat by memorising a car's color or background.

</td>
</tr>
</table>

<br>

## Quick Start

```bash
git clone https://github.com/Got950/Carspect-.git
cd Carspect-
pip install tensorflow numpy pandas

python test_predict.py --test_dir path/to/car_photos
```

Results are saved as a CSV with `image_name, prediction, confidence`:

| Flag | Default | What it does |
| --- | --- | --- |
| `--model` | `output/model_quantized.tflite` | TFLite model to run |
| `--threshold` | `0.5` | Below this confidence the prediction is `unknown` |
| `--output_csv` | `predictions.csv` | Where results are saved |

<br>

## How It Works

```mermaid
flowchart LR
    A["📷 Car photos +<br/>part polygons"] --> B["📐 Area-based<br/>label derivation"]
    B --> C["🧹 Model-assisted<br/>label cleaning"]
    C --> D["🧠 MobileNetV2<br/>two-phase training"]
    D --> E["📦 ONNX → TFLite<br/>float32 + quantized"]
    E --> F["📱 On-device<br/>viewpoint + confidence"]
    F --> G["🎯 Damage mapped to<br/>the right side"]

    style A fill:#1f2937,stroke:#58a6ff,color:#e6edf3
    style B fill:#1f2937,stroke:#58a6ff,color:#e6edf3
    style C fill:#1f2937,stroke:#a371f7,color:#e6edf3
    style D fill:#1f2937,stroke:#a371f7,color:#e6edf3
    style E fill:#1f2937,stroke:#f778ba,color:#e6edf3
    style F fill:#1f2937,stroke:#f778ba,color:#e6edf3
    style G fill:#2ea44f,stroke:#2ea44f,color:#ffffff
```

<details>
<summary><b>1 · Turning part polygons into viewpoint labels</b> &nbsp;<code>data_preparation.py</code></summary>
<br>

The dataset covers 61 folders (~3,900 images) annotated with **part polygons** (bonnet, rear bumper, left fender and so on) but **no viewpoint labels**.

Counting visible parts isn't enough: a tiny scratch on the rear bumper shouldn't make a photo "rear" when 80% of the frame is the left side. So Carspect computes each polygon's **area** with the shoelace formula and groups the parts:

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
<summary><b>2 · Letting the model fix its own labels</b> &nbsp;<code>clean_labels.py</code></summary>
<br>

Heuristics make mistakes at class boundaries. After an initial training run, the model reviews every label: when it is **> 90% confident** in a different but **adjacent** class, the label is corrected. Opposite flips (front ↔ rear) are never allowed, since those are annotation errors rather than ambiguity.

</details>

<details>
<summary><b>3 · Training</b> &nbsp;<code>train.py</code></summary>
<br>

| | |
| --- | --- |
| **Backbone** | MobileNetV2 (ImageNet), 2.2M params, TFLite-friendly |
| **Head** | GlobalAvgPool → BatchNorm → Dropout(0.3) → Dense(6) |
| **Input** | 288×288, the extra resolution separates `front` from `frontleft` |
| **Optimiser** | AdamW, label smoothing 0.1, grad clip 1.0, class weights |

| Phase | What trains | Epochs | LR | Extras |
| --- | --- | :---: | :---: | --- |
| 1 | Head only | 12 | 1e-3 | Cosine decay, 2-epoch warmup |
| 2 | Top 7 backbone blocks + head | 20 | 5e-5 | Mixup (α = 0.2) |

**Augmentation:** rotation ±10°, color jitter, affine scale 0.9–1.1×, and the **mirror-aware flip**.

</details>

<details>
<summary><b>4 · Shipping to the edge</b> &nbsp;<code>convert_to_tflite.py</code></summary>
<br>

**PyTorch → ONNX (opset 13) → TF SavedModel (onnx2tf) → TFLite**

| Model | Size | Mean latency (x86 CPU) |
| --- | :---: | :---: |
| `model_float32.tflite` | 8.49 MB | 70 ms · 14.3 FPS |
| `model_quantized.tflite` | **2.40 MB** (-72%) | built for mobile NPU / NNAPI |

> [!NOTE]
> Dynamic-range quantization shrinks the model but isn't faster on desktop x86. It shines on phone accelerators.

</details>

<br>

## Results

<div align="center">

| <h2>88.0%</h2>accuracy with TTA | <h2>0.87</h2>macro F1 | <h2>2.4 MB</h2>quantized model | <h2>14.3</h2>FPS on CPU |
| :---: | :---: | :---: | :---: |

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

<details>
<summary><b>Per-class scores</b></summary>
<br>

| Class | Precision | Recall | F1 |
| --- | :---: | :---: | :---: |
| front | 0.93 | 0.90 | **0.91** |
| frontleft | 0.79 | 0.90 | 0.84 |
| frontright | 0.88 | 0.88 | 0.88 |
| rear | 0.85 | 0.91 | 0.88 |
| rearleft | 0.91 | 0.80 | 0.85 |
| rearright | 0.87 | 0.89 | 0.88 |

</details>

> [!TIP]
> Mistakes are almost always between **neighbouring** views (e.g. `frontleft` ↔ `front`). Opposite views are nearly never confused: only **4 front ↔ rear errors** in 791 validation images.

### What the model looks at

Grad-CAM shows it focuses on the right evidence: bumpers for front vs rear, doors and fenders for left vs right, and lamp angles for diagonal views.

<div align="center">
<img src="output/gradcam/gradcam_grid.png" alt="Grad-CAM attention maps" width="95%">
</div>

### What moved the needle

| Change | Accuracy | |
| --- | :---: | --- |
| Baseline (224px, heuristic labels) | 85.2% | `██████████████████████████████████▏` |
| + Model-assisted label cleaning | 86.2% | `██████████████████████████████████▌` |
| + 288×288 input | 87.2% | `██████████████████████████████████▉` |
| + Mixup in phase 2 | 87.7% | `███████████████████████████████████▏` |
| + Test-time augmentation | **88.0%** | `███████████████████████████████████▎` |

<details>
<summary><b>What didn't work</b></summary>
<br>

- **Deeper head** (1280 → 256 → 6): more params, no gain
- **Heavy augmentation** (perspective, random erasing, strong jitter): 85.6% → 83.8%
- **Label smoothing 0.05 vs 0.1:** no difference
- **Dropout 0.4 vs 0.3:** slightly worse

</details>

<br>

## Reproduce from Scratch

> [!IMPORTANT]
> The raw dataset isn't included. Place the vehicle folders (images + `via_region_data.json`) in the repo root first.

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
├── assets/                 README banner and showcase
└── output/                 models, plots, reports, Grad-CAM, error grids
```

</details>

<br>

## Roadmap

- [x] Viewpoint labels derived from part geometry
- [x] Model-assisted label cleaning
- [x] TFLite export (float32 + quantized)
- [ ] Plug in a damage detector and output per-panel damage reports
- [ ] Full-integer quantization with calibration data for NPU speed-ups
- [ ] Knowledge distillation from a larger teacher model

<br>

<div align="center">

Built as part of the ClearQuote CV Engineer assignment.

**If Carspect helped you, consider giving it a ⭐**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:58a6ff,50:a371f7,100:f778ba&height=120&section=footer" width="100%" alt="">

</div>
