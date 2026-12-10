# test_predict.py
# Run inference on test images using the TFLite model.
#
# Usage:
#   python test_predict.py --test_dir ./test_images
#   python test_predict.py --test_dir ./test_images --model output/model_float32.tflite
#   python test_predict.py --test_dir ./test_images --threshold 0.6

import os
import argparse
import logging

import numpy as np
import pandas as pd

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]
IMG_SIZE = 288
SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# imagenet normalization (same as training)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(model_path):
    interp = tf.lite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp, interp.get_input_details(), interp.get_output_details()


def preprocess(image_path):
    try:
        raw = tf.io.read_file(image_path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = img.numpy().astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        return img
    except Exception as e:
        logger.warning("Couldn't load %s: %s", image_path, e)
        return None


def predict_single(interp, inp_details, out_details, image):
    input_data = np.expand_dims(image, axis=0)
    interp.set_tensor(inp_details[0]['index'], input_data)
    interp.invoke()
    logits = interp.get_tensor(out_details[0]['index'])[0]
    # softmax
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / exp_logits.sum()
    return probs


def find_images(test_dir):
    found = []
    for root, dirs, files in os.walk(test_dir):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in SUPPORTED_EXT:
                found.append(os.path.join(root, fname))
    return found


def main():
    parser = argparse.ArgumentParser(description="Car viewpoint prediction (TFLite)")
    parser.add_argument('--test_dir', required=True, help="Folder with test images")
    parser.add_argument('--model', default=None, help="TFLite model path")
    parser.add_argument('--threshold', type=float, default=0.5,
                        help="Confidence threshold, below = 'unknown'")
    parser.add_argument('--output_csv', default='predictions.csv')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.model is None:
        # try quantized first, fall back to float
        args.model = os.path.join(base_dir, 'output', 'model_quantized.tflite')
        if not os.path.exists(args.model):
            args.model = os.path.join(base_dir, 'output', 'model_float32.tflite')

    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}")
        return
    if not os.path.isdir(args.test_dir):
        print(f"Directory not found: {args.test_dir}")
        return

    print(f"Loading model: {args.model}")
    interp, inp_det, out_det = load_model(args.model)

    images = find_images(args.test_dir)
    print(f"Found {len(images)} images")

    if not images:
        print(f"No images found. Supported: {', '.join(SUPPORTED_EXT)}")
        return

    results = []
    for i, path in enumerate(images):
        img = preprocess(path)
        if img is None:
            results.append({"image_name": os.path.basename(path), "prediction": "error", "confidence": 0.0})
            continue

        probs = predict_single(interp, inp_det, out_det, img)
        pred_idx = int(np.argmax(probs))
        conf = float(probs[pred_idx])

        pred = CLASSES[pred_idx] if conf >= args.threshold else "unknown"
        results.append({
            "image_name": os.path.basename(path),
            "prediction": pred,
            "confidence": round(conf, 4),
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(images):
            print(f"  {i+1}/{len(images)} done")

    df = pd.DataFrame(results)
    print(f"\nPredictions:\n{df['prediction'].value_counts().to_string()}")

    df.to_csv(args.output_csv, index=False)
    print(f"\nSaved to {args.output_csv}")
    print(f"\nSample:\n{df.head(10).to_string(index=False)}")

    return df


if __name__ == "__main__":
    main()
