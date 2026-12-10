# train.py - viewpoint classifier training (MobileNetV2 + PyTorch)
# Two-phase transfer learning: frozen head training, then backbone fine-tuning
# Uses cosine warmup scheduler and domain-aware horizontal flip augmentation

import os
import csv
import math
import random
import logging
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 288  # bumped from 224 — helps distinguish front vs frontleft
SEED = 42

# horizontal flip needs to swap left<->right labels
FLIP_MAP = {
    "front": "front", "rear": "rear",
    "frontleft": "frontright", "frontright": "frontleft",
    "rearleft": "rearright", "rearright": "rearleft",
}
FLIP_IDX_MAP = {CLASS_TO_IDX[k]: CLASS_TO_IDX[v] for k, v in FLIP_MAP.items()}


class CarViewpointDataset(Dataset):
    """Custom dataset that handles the domain-aware flip augmentation."""

    def __init__(self, records, transform=None, training=False):
        self.records = records
        self.transform = transform
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))

        # domain-aware flip: swap left/right labels when flipping
        if self.training and random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            label = FLIP_IDX_MAP[label]

        if self.transform:
            img = self.transform(img)
        return img, label


class TTADataset(Dataset):
    """Returns both original and flipped versions for test-time augmentation."""

    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))

        img_orig = self.transform(img)
        img_flip = self.transform(img.transpose(Image.FLIP_LEFT_RIGHT))
        return img_orig, img_flip, label


def load_labels_csv(csv_path, dataset_root):
    records = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            label = row['label']
            if label not in CLASS_TO_IDX:
                continue
            img_path = os.path.join(dataset_root, row['folder'], row['filename'])
            if os.path.exists(img_path):
                records.append((img_path, CLASS_TO_IDX[label], row['folder']))
    return records


def folder_level_split(records, val_fraction=0.2, seed=SEED):
    """Split by folder, not by image — prevents leakage from same-vehicle shots."""
    rng = random.Random(seed)
    folder_to_records = defaultdict(list)
    for path, label, folder in records:
        folder_to_records[folder].append((path, label))

    folders = list(folder_to_records.keys())
    rng.shuffle(folders)

    target_val = int(len(records) * val_fraction)
    val_records, train_records = [], []
    val_count = 0
    val_folders = set()

    for folder in folders:
        if val_count < target_val:
            val_records.extend(folder_to_records[folder])
            val_count += len(folder_to_records[folder])
            val_folders.add(folder)
        else:
            train_records.extend(folder_to_records[folder])

    logger.info("Split: %d train (%d folders), %d val (%d folders)",
                len(train_records), len(folders) - len(val_folders),
                len(val_records), len(val_folders))
    return train_records, val_records


def compute_class_weights(records, device):
    counts = Counter(label for _, label in records)
    total = sum(counts.values())
    n = len(CLASSES)
    weights = [total / (n * counts.get(i, 1)) for i in range(n)]
    logger.info("Class weights: %s", {CLASSES[i]: f"{w:.2f}" for i, w in enumerate(weights)})
    return torch.tensor(weights, dtype=torch.float32).to(device)


class CosineWarmupScheduler:
    """Linear warmup for a few epochs then cosine decay. Helps with early instability."""

    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = optimizer.param_groups[0]['lr']
        self.min_lr = min_lr

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr


class ViewpointModel(nn.Module):
    def __init__(self, num_classes=6, dropout=0.3):
        super().__init__()
        backbone = models.mobilenet_v2(pretrained=True)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        # tried a 256-unit hidden layer here but it didn't help — simpler is better
        self.head = nn.Sequential(
            nn.BatchNorm1d(1280),
            nn.Dropout(dropout),
            nn.Linear(1280, num_classes),
        )
        self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_top_layers(self, num_blocks=5):
        total_blocks = len(self.features)
        for i, block in enumerate(self.features):
            if i >= total_blocks - num_blocks:
                for param in block.parameters():
                    param.requires_grad = True
        trainable = sum(p.numel() for p in self.features.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in self.features.parameters())
        logger.info("Unfroze %d/%d backbone params", trainable, total_p)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.head(x)


def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)  # keep lambda >= 0.5 so original dominates
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, loader, criterion, optimizer, device,
                    max_grad_norm=1.0, use_mixup=True, mixup_alpha=0.2):
    model.train()
    running_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        if use_mixup:
            imgs, targets_a, targets_b, lam = mixup_data(imgs, labels, mixup_alpha)
            optimizer.zero_grad()
            out = model(imgs)
            loss = mixup_criterion(criterion, out, targets_a, targets_b, lam)
        else:
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, pred = out.max(1)
        correct += pred.eq(labels).sum().item()
        total += imgs.size(0)

    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)

            running_loss += loss.item() * imgs.size(0)
            _, pred = out.max(1)
            correct += pred.eq(labels).sum().item()
            total += imgs.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def evaluate_tta(model, loader, device):
    """Average predictions from original + flipped (with label remapping)."""
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    flip_lut = torch.tensor([FLIP_IDX_MAP[i] for i in range(len(CLASSES))], device=device)

    with torch.no_grad():
        for img_orig, img_flip, labels in loader:
            img_orig, img_flip, labels = img_orig.to(device), img_flip.to(device), labels.to(device)

            probs_orig = torch.softmax(model(img_orig), dim=1)
            probs_flip = torch.softmax(model(img_flip), dim=1)[:, flip_lut]

            avg_probs = (probs_orig + probs_flip) / 2
            _, pred = avg_probs.max(1)

            correct += pred.eq(labels).sum().item()
            total += labels.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return correct / total, np.array(all_preds), np.array(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--labels_csv', default=None)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs_phase1', type=int, default=12)
    parser.add_argument('--epochs_phase2', type=int, default=20)
    parser.add_argument('--lr_phase1', type=float, default=1e-3)
    parser.add_argument('--lr_phase2', type=float, default=5e-5)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--output_dir', default=None)
    args = parser.parse_args()

    if args.labels_csv is None:
        args.labels_csv = os.path.join(args.dataset_root, 'labels.csv')
    if args.output_dir is None:
        args.output_dir = os.path.join(args.dataset_root, 'output')
    os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    # --- load data ---
    logger.info("Loading labels from %s", args.labels_csv)
    records = load_labels_csv(args.labels_csv, args.dataset_root)
    logger.info("Loaded %d images", len(records))

    for cls in CLASSES:
        cnt = sum(1 for _, l, _ in records if l == CLASS_TO_IDX[cls])
        logger.info("  %-12s %d", cls, cnt)

    train_records, val_records = folder_level_split(records)
    class_weights = compute_class_weights(train_records, device)

    # augmentation — kept it simple, heavy augmentation actually hurt accuracy
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(0, scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = CarViewpointDataset(train_records, train_transform, training=True)
    val_ds = CarViewpointDataset(val_records, val_transform, training=False)
    tta_ds = TTADataset(val_records, val_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    tta_loader = DataLoader(tta_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)

    # --- model ---
    model = ViewpointModel(num_classes=len(CLASSES), dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {total_p} total, {trainable_p} trainable")

    # ============================================================
    # PHASE 1: train classification head only
    # ============================================================
    logger.info("=" * 50)
    logger.info("PHASE 1: head only (%d epochs)", args.epochs_phase1)
    logger.info("=" * 50)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr_phase1, weight_decay=1e-4)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=2, total_epochs=args.epochs_phase1)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0
    patience = 0

    for epoch in range(1, args.epochs_phase1 + 1):
        lr = scheduler.step(epoch - 1)
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, use_mixup=False)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        logger.info("Epoch %2d/%d  loss=%.4f acc=%.4f  val_loss=%.4f val_acc=%.4f  lr=%.1e",
                     epoch, args.epochs_phase1, t_loss, t_acc, v_loss, v_acc, lr)

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
            patience = 0
        else:
            patience += 1
            if patience >= 6:
                logger.info("Early stopping at epoch %d", epoch)
                break

    # ============================================================
    # PHASE 2: fine-tune top backbone blocks + mixup
    # ============================================================
    logger.info("=" * 50)
    logger.info("PHASE 2: fine-tuning (%d epochs)", args.epochs_phase2)
    logger.info("=" * 50)

    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth")))
    model.unfreeze_top_layers(num_blocks=7)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr_phase2, weight_decay=1e-4)
    scheduler = CosineWarmupScheduler(optimizer, warmup_epochs=2, total_epochs=args.epochs_phase2)
    patience = 0
    phase1_epochs = len(history["train_loss"])

    for epoch in range(1, args.epochs_phase2 + 1):
        lr = scheduler.step(epoch - 1)
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                        use_mixup=True, mixup_alpha=0.2)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        logger.info("Epoch %2d/%d  loss=%.4f acc=%.4f  val_loss=%.4f val_acc=%.4f  lr=%.1e",
                     epoch, args.epochs_phase2, t_loss, t_acc, v_loss, v_acc, lr)

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
            patience = 0
        else:
            patience += 1
            if patience >= 7:
                logger.info("Early stopping at epoch %d", epoch)
                break

    # ============================================================
    # Final evaluation
    # ============================================================
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth")))
    v_loss, v_acc, v_preds, v_true = evaluate(model, val_loader, criterion, device)
    print(f"\nBest val accuracy: {best_val_acc:.4f}")

    tta_acc, tta_preds, tta_true = evaluate_tta(model, tta_loader, device)
    print(f"TTA val accuracy:  {tta_acc:.4f}")

    from sklearn.metrics import classification_report, confusion_matrix

    # pick whichever is better
    use_tta = tta_acc > v_acc
    final_preds = tta_preds if use_tta else v_preds
    final_true = tta_true if use_tta else v_true
    final_acc = max(v_acc, tta_acc)

    report = classification_report(final_true, final_preds, target_names=CLASSES)
    print(f"\n{report}")

    cm = confusion_matrix(final_true, final_preds)
    print("Confusion Matrix:")
    print(cm)

    # save report
    with open(os.path.join(args.output_dir, "classification_report.txt"), "w") as f:
        f.write(f"Best Validation Accuracy: {final_acc:.4f}\n")
        f.write(f"Standard: {v_acc:.4f} | TTA: {tta_acc:.4f}\n\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n{cm}\n")

    # export ONNX for tflite conversion
    logger.info("Exporting ONNX...")
    model.eval()
    model.cpu()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    onnx_path = os.path.join(args.output_dir, "model.onnx")
    torch.onnx.export(model, dummy, onnx_path,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=13)
    print(f"Saved ONNX: {onnx_path}")

    # --- plots ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ep = range(1, len(history["train_acc"]) + 1)

        ax1.plot(ep, history["train_acc"], 'b-', label="Train")
        ax1.plot(ep, history["val_acc"], 'r-', label="Val")
        ax1.axvline(x=phase1_epochs, color='gray', ls='--', alpha=0.5, label="Fine-tune start")
        ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(alpha=0.3)

        ax2.plot(ep, history["train_loss"], 'b-', label="Train")
        ax2.plot(ep, history["val_loss"], 'r-', label="Val")
        ax2.axvline(x=phase1_epochs, color='gray', ls='--', alpha=0.5, label="Fine-tune start")
        ax2.set_title("Loss"); ax2.legend(); ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "training_curves.png"), dpi=150)
        plt.close()

        # confusion matrix plot
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max()/2 else 'black')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
        plt.close()
        print("Saved plots")
    except ImportError:
        print("matplotlib not installed, skipping plots")

    print(f"\nDone! Final accuracy: {final_acc:.4f}")


if __name__ == "__main__":
    main()
