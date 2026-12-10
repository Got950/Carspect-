# error_analysis.py
# Looks at what the model gets wrong on the validation set.
# Groups errors by confusion pairs and saves visualizations.
#
# python error_analysis.py
# python error_analysis.py --top_k 8

import os
import csv
import random
import argparse
import logging
from collections import defaultdict

import numpy as np
import torch
from torchvision import transforms
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 288
SEED = 42


def load_labels(csv_path, dataset_root):
    recs = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['label'] not in CLASS_TO_IDX:
                continue
            p = os.path.join(dataset_root, row['folder'], row['filename'])
            if os.path.exists(p):
                recs.append((p, CLASS_TO_IDX[row['label']], row['folder']))
    return recs


def split_by_folder(records, val_frac=0.2):
    rng = random.Random(SEED)
    by_folder = defaultdict(list)
    for path, label, folder in records:
        by_folder[folder].append((path, label))
    folders = list(by_folder.keys())
    rng.shuffle(folders)

    target = int(len(records) * val_frac)
    val, train = [], []
    cnt = 0
    for f in folders:
        if cnt < target:
            val.extend(by_folder[f])
            cnt += len(by_folder[f])
        else:
            train.extend(by_folder[f])
    return train, val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--labels_csv', default=None)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--top_k', type=int, default=5)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    if not args.labels_csv:
        args.labels_csv = os.path.join(args.dataset_root, 'labels.csv')
    if not args.model_path:
        args.model_path = os.path.join(base, 'output', 'best_model.pth')
    if not args.output_dir:
        args.output_dir = os.path.join(base, 'output', 'error_analysis')
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from train import ViewpointModel
    model = ViewpointModel(num_classes=len(CLASSES), dropout=0.3)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device).eval()

    records = load_labels(args.labels_csv, args.dataset_root)
    _, val_recs = split_by_folder(records)

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    errors = defaultdict(list)
    correct = 0
    total = 0

    print(f"Running on {len(val_recs)} val images...")

    with torch.no_grad():
        for path, true_lbl in val_recs:
            try:
                img = Image.open(path).convert('RGB')
            except:
                continue

            inp = val_tf(img).unsqueeze(0).to(device)
            probs = torch.softmax(model(inp), dim=1)[0].cpu().numpy()
            pred = int(np.argmax(probs))
            conf = float(probs[pred])

            total += 1
            if pred == true_lbl:
                correct += 1
            else:
                errors[(CLASSES[true_lbl], CLASSES[pred])].append({
                    'path': path, 'true': CLASSES[true_lbl],
                    'pred': CLASSES[pred], 'conf': conf, 'probs': probs,
                })

    n_errors = sum(len(v) for v in errors.values())
    acc = 100 * correct / total
    print(f"Accuracy: {correct}/{total} ({acc:.1f}%)")
    print(f"Errors: {n_errors}")

    sorted_pairs = sorted(errors.items(), key=lambda x: -len(x[1]))

    # text report
    rpt = os.path.join(args.output_dir, "error_report.txt")
    with open(rpt, 'w') as f:
        f.write(f"Error Analysis\n{'='*40}\n")
        f.write(f"Accuracy: {correct}/{total} ({acc:.2f}%)\n")
        f.write(f"Misclassifications: {n_errors}\n\n")
        f.write(f"{'True':>12} -> {'Predicted':>12}  Count  Avg Conf\n")
        f.write("-" * 50 + "\n")
        for (t, p), items in sorted_pairs:
            avg_c = np.mean([e['conf'] for e in items])
            f.write(f"{t:>12} -> {p:>12}  {len(items):5d}  {avg_c:.3f}\n")
    print(f"Report: {rpt}")

    # visualize top confusion pairs
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for (true_cls, pred_cls), items in sorted_pairs[:6]:
        worst = sorted(items, key=lambda x: -x['conf'])[:args.top_k]
        n = len(worst)
        fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
        if n == 1:
            axes = [axes]

        for i, item in enumerate(worst):
            img = Image.open(item['path']).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            axes[i].imshow(np.array(img))
            axes[i].set_title(f"T:{item['true']}\nP:{item['pred']} ({item['conf']:.2f})",
                             fontsize=9, color='red')
            axes[i].axis('off')

        plt.suptitle(f"{true_cls} misclassified as {pred_cls} ({len(items)} total)", fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"errors_{true_cls}_as_{pred_cls}.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    # error heatmap
    err_matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for (t, p), items in errors.items():
        err_matrix[CLASS_TO_IDX[t]][CLASS_TO_IDX[p]] = len(items)

    if err_matrix.sum() > 0:
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(err_matrix, cmap='Reds')
        ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right')
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Error Distribution")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if err_matrix[i, j] > 0:
                    ax.text(j, i, str(err_matrix[i, j]), ha='center', va='center',
                            color='white' if err_matrix[i, j] > err_matrix.max()/2 else 'black')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "error_heatmap.png"), dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Visualizations saved to {args.output_dir}")


if __name__ == "__main__":
    main()
