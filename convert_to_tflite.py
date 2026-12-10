# convert_to_tflite.py
# Converts trained PyTorch model -> ONNX -> TFLite
# Uses onnx2tf because onnx-tf kept choking on Unsqueeze ops

import os
import sys
import argparse
import logging
import shutil
import subprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def convert_onnx_to_tflite(onnx_path, output_dir):
    logger.info("Running onnx2tf...")
    savedmodel_dir = os.path.join(output_dir, "tf_savedmodel")
    cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", onnx_path,
        "-o", savedmodel_dir,
        "-oiqt",
        "-ioqd", "uint8",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        logger.error("onnx2tf failed:\n%s", result.stderr)
        raise RuntimeError("onnx2tf conversion failed")
    print("onnx2tf done")


def savedmodel_to_tflite(savedmodel_dir, output_path, quantize=False):
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(savedmodel_dir)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    label = "quantized" if quantize else "float32"
    print(f"  {label}: {output_path} ({size_mb:.2f} MB)")
    return size_mb


def verify_tflite(tflite_path):
    """Sanity check — make sure the model actually loads and runs."""
    import numpy as np
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    logger.info("  Input: %s %s | Output: %s %s",
                inp['shape'], inp['dtype'], out['shape'], out['dtype'])

    dummy = np.random.rand(*inp['shape']).astype(inp['dtype'])
    interp.set_tensor(inp['index'], dummy)
    interp.invoke()
    result = interp.get_tensor(out['index'])
    logger.info("  Inference OK, output shape: %s", result.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx_path', default=None)
    parser.add_argument('--output_dir', default=None)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    if args.onnx_path is None:
        args.onnx_path = os.path.join(base, 'output', 'model.onnx')
    if args.output_dir is None:
        args.output_dir = os.path.join(base, 'output')
    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.onnx_path):
        print(f"ERROR: ONNX not found at {args.onnx_path}")
        return

    savedmodel_dir = os.path.join(args.output_dir, 'tf_savedmodel')
    if os.path.exists(savedmodel_dir):
        shutil.rmtree(savedmodel_dir)

    convert_onnx_to_tflite(args.onnx_path, args.output_dir)

    # check if onnx2tf already generated tflite files
    if os.path.exists(savedmodel_dir):
        for f in os.listdir(savedmodel_dir):
            if f.endswith('.tflite'):
                logger.info("Found auto-generated: %s", f)

    float_path = os.path.join(args.output_dir, 'model_float32.tflite')
    quant_path = os.path.join(args.output_dir, 'model_quantized.tflite')

    print("\nConverting SavedModel -> TFLite:")
    float_size = savedmodel_to_tflite(savedmodel_dir, float_path, quantize=False)
    quant_size = savedmodel_to_tflite(savedmodel_dir, quant_path, quantize=True)

    reduction = (1 - quant_size / float_size) * 100
    print(f"\nSize: float={float_size:.2f}MB, quant={quant_size:.2f}MB ({reduction:.1f}% smaller)")

    print("\nVerifying models:")
    verify_tflite(float_path)
    verify_tflite(quant_path)

    # clean up the intermediate savedmodel dir
    shutil.rmtree(savedmodel_dir, ignore_errors=True)
    print("\nDone!")


if __name__ == "__main__":
    main()
