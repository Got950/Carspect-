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

[Running it](#running-it) •
[The problem](#the-problem) •
[How I approached it](#how-i-approached-it) •
[Results](#results) •
[Training it yourself](#training-it-yourself)

</div>

---

Carspect figures out which side of a car a photo was taken from. It's meant to sit inside a car damage inspection flow: once you know the viewpoint of a photo, you know which side of the car any damage in it belongs to.

There are 6 classes: `front`, `frontleft`, `frontright`, `rear`, `rearleft`, `rearright`.

The model is a MobileNetV2 trained in PyTorch and converted to TFLite so it can run on a phone. It gets 88% accuracy on held-out vehicles and the quantized model is 2.4 MB.

I built this for the ClearQuote CV Engineer assignment.

## Running it

You only need three packages for inference:

```bash
pip install tensorflow numpy pandas
python test_predict.py --test_dir path/to/images
```

This writes `predictions.csv` with `image_name`, `prediction` and `confidence`. If the model is less than 50% sure, the prediction is `unknown` instead of a guess.

Options:

- `--model` which TFLite model to use (defaults to `output/model_quantized.tflite`)
- `--threshold` confidence cutoff (default `0.5`)
- `--output_csv` where to save the results

## The problem

The dataset has car photos annotated with polygons around individual parts (bonnet, rear bumper, left fender and so on), but no viewpoint labels at all. So the first job was working out the viewpoint from the parts.

There are 61 folders, about 3,900 annotated images in total. The annotations were a bit messy (mixed casing like "Roof" vs "roof", `partial_` prefixes, a few parts that show up once or twice), so those get cleaned up first.

## How I approached it

### Getting labels from the annotations

Just counting which parts are visible doesn't work. A small scratch annotation on the rear bumper shouldn't make a photo "rear" when most of the frame is the left side of the car.

So I compute the actual area of each part polygon (shoelace formula), group the parts into front, rear, left and right, and compare the totals:

- if the sides are under 10% of the total area, it's a straight `front` or `rear` view
- otherwise it's a diagonal view, made of the bigger end plus the bigger side (front + left = `frontleft`)

That gave 3,828 labels. 90 images were too ambiguous to call (mostly dead-on side views) and are listed in `unlabeled_images.csv`.

### Cleaning the labels

The rule-based labels aren't perfect near the class boundaries. After training a first model, I ran it over every image, and wherever it was more than 90% sure of a different but neighbouring class, I changed the label. It was never allowed to flip front to rear, since that would be an annotation mistake rather than a borderline case. This fixed 19 labels and was worth about 1% accuracy.

### Training

- MobileNetV2 pretrained on ImageNet, with a small head (pooling, batch norm, dropout 0.3, linear layer)
- 288x288 input. Going up from 224 made a real difference for telling `front` from `frontleft`
- Phase 1: only the head trains, 12 epochs at lr 1e-3
- Phase 2: the top 7 backbone blocks are unfrozen too, 20 epochs at lr 5e-5, with mixup
- AdamW, label smoothing 0.1, class weights, early stopping

One detail that mattered: when an image is flipped horizontally during augmentation, the label has to flip too (`frontleft` becomes `frontright`). A normal flip would quietly break the labels.

I split train and validation by folder (vehicle), not by image. Photos of the same car end up very similar, so a random split would make the validation score look better than it really is.

### Converting to TFLite

PyTorch → ONNX → TensorFlow (via onnx2tf) → TFLite. I tried onnx-tf first but it kept failing on some operators.

| Model | Size | CPU latency |
| --- | --- | --- |
| `model_float32.tflite` | 8.49 MB | ~70 ms (14 FPS) |
| `model_quantized.tflite` | 2.40 MB | slower on x86, meant for phone hardware |

## Results

88.0% validation accuracy with test-time augmentation (86.2% without), macro F1 0.87, on 791 images from vehicles the model never saw in training.

![Confusion matrix](output/confusion_matrix.png)

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| front | 0.93 | 0.90 | 0.91 |
| frontleft | 0.79 | 0.90 | 0.84 |
| frontright | 0.88 | 0.88 | 0.88 |
| rear | 0.85 | 0.91 | 0.88 |
| rearleft | 0.91 | 0.80 | 0.85 |
| rearright | 0.87 | 0.89 | 0.88 |

Most of the mistakes are between neighbouring views, like `frontleft` vs `front`. It almost never mixes up front and rear (4 times in the whole validation set). A lot of the remaining errors are photos where I'd honestly struggle to pick a label myself.

Grad-CAM shows it's looking at sensible things: bumpers for front vs rear, doors and fenders for left vs right.

![Grad-CAM](output/gradcam/gradcam_grid.png)

What helped, roughly in order:

| Change | Accuracy |
| --- | --- |
| Starting point (224px, rule-based labels) | 85.2% |
| Label cleaning | +1.0% |
| 288px input | +1.0% |
| Mixup in phase 2 | +0.5% |
| Test-time augmentation | +0.3% |

Things that didn't help: a deeper classification head, heavier augmentation (it actually dropped accuracy from 85.6% to 83.8%), and more dropout.

## Training it yourself

The raw images aren't in this repo. Put the vehicle folders in the project root and run:

```bash
pip install -r requirements.txt

python data_preparation.py                        # annotations -> labels.csv
python clean_labels.py                            # -> labels_cleaned.csv
python train.py --labels_csv labels_cleaned.csv   # about 14 min on an RTX 4060
python convert_to_tflite.py                       # -> TFLite models
```

There are also `gradcam.py`, `error_analysis.py` and `benchmark.py` if you want to dig into the results.

## What I'd do next

- Connect it to a damage detector so the output is a per-panel damage report
- Full integer quantization, which should actually be fast on phone NPUs
- Get proper human viewpoint labels. The labels are the main thing holding accuracy back
