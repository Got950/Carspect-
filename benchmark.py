# benchmark.py — measure tflite inference speed
# python benchmark.py
# python benchmark.py --num_runs 200

import os
import time
import argparse
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

IMG_SIZE = 288


def bench(model_path, num_runs=100, warmup=10):
    interp = tf.lite.Interpreter(model_path=model_path, num_threads=4)
    interp.allocate_tensors()

    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    dummy = np.random.rand(*inp['shape']).astype(np.float32)

    # warmup
    for _ in range(warmup):
        interp.set_tensor(inp['index'], dummy)
        interp.invoke()

    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        interp.set_tensor(inp['index'], dummy)
        interp.invoke()
        times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    return {
        'model': os.path.basename(model_path),
        'size_mb': os.path.getsize(model_path) / (1024*1024),
        'input_shape': list(inp['shape']),
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'fps': 1000.0 / np.mean(times),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--num_runs', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=20)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    if not args.output_dir:
        args.output_dir = os.path.join(base, 'output')

    models = [
        os.path.join(args.output_dir, 'model_float32.tflite'),
        os.path.join(args.output_dir, 'model_quantized.tflite'),
    ]

    results = []
    for mp in models:
        if not os.path.exists(mp):
            print(f"  skipping {mp} (not found)")
            continue
        print(f"Benchmarking {os.path.basename(mp)} ({args.num_runs} runs)...")
        results.append(bench(mp, args.num_runs, args.warmup))

    if not results:
        print("No models found!")
        return

    print(f"\n{'='*65}")
    print(f"  Benchmark Results  (TF {tf.__version__})")
    print(f"{'='*65}")
    print(f"{'Model':<28} {'Size':>7} {'Mean':>8} {'P50':>8} {'P95':>8} {'FPS':>7}")
    print("-" * 65)
    for r in results:
        print(f"{r['model']:<28} {r['size_mb']:>6.2f}M {r['mean_ms']:>7.1f}ms "
              f"{r['median_ms']:>7.1f}ms {r['p95_ms']:>7.1f}ms {r['fps']:>6.1f}")

    if len(results) == 2:
        speedup = results[0]['mean_ms'] / results[1]['mean_ms']
        size_red = (1 - results[1]['size_mb'] / results[0]['size_mb']) * 100
        print(f"\nQuantized: {size_red:.0f}% smaller, {speedup:.2f}x speed ratio")
    print(f"{'='*65}")

    # save report
    rpt = os.path.join(args.output_dir, 'benchmark_report.txt')
    with open(rpt, 'w') as f:
        f.write(f"TFLite Benchmark (TF {tf.__version__}, {args.num_runs} runs)\n\n")
        for r in results:
            f.write(f"{r['model']}\n")
            f.write(f"  Size:    {r['size_mb']:.2f} MB\n")
            f.write(f"  Mean:    {r['mean_ms']:.2f} ms\n")
            f.write(f"  Median:  {r['median_ms']:.2f} ms\n")
            f.write(f"  P95:     {r['p95_ms']:.2f} ms\n")
            f.write(f"  P99:     {r['p99_ms']:.2f} ms\n")
            f.write(f"  FPS:     {r['fps']:.1f}\n\n")
    print(f"Report saved: {rpt}")


if __name__ == "__main__":
    main()
