# gradcam.py — Grad-CAM visualizations
# Shows which parts of the image the model is looking at for each prediction.
#
# Usage:
#   python gradcam.py --image_dir <path>
#   python gradcam.py --image_dir <path> --num_images 5

import os
import random
import argparse
import logging

import numpy as np
import torch
from torchvision import transforms
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]
IMG_SIZE = 288
SUPPORTED_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(
            lambda mod, inp, out: setattr(self, 'activations', out.detach()))
        target_layer.register_full_backward_hook(
            lambda mod, gi, go: setattr(self, 'gradients', go[0].detach()))

    def generate(self, input_tensor, target_class=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        output[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        # normalize to [0, 1]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return cam, target_class, probs


def load_model(model_path, device):
    from train import ViewpointModel
    model = ViewpointModel(num_classes=len(CLASSES), dropout=0.3)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    # need gradients enabled for cam even in eval mode
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def overlay_heatmap(image, cam, alpha=0.5):
    import matplotlib.cm as cm

    cam_resized = np.array(
        Image.fromarray(cam).resize((image.size[0], image.size[1]), Image.BILINEAR))
    heatmap = (cm.jet(cam_resized)[:, :, :3] * 255).astype(np.uint8)
    img_arr = np.array(image)
    blended = (alpha * heatmap + (1 - alpha) * img_arr).clip(0, 255).astype(np.uint8)
    return blended


def find_images(directory, num_images=None):
    imgs = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXT:
                imgs.append(os.path.join(root, f))
    if num_images and len(imgs) > num_images:
        random.seed(42)
        random.shuffle(imgs)
        imgs = imgs[:num_images]
    return imgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--num_images', type=int, default=12)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    if not args.model_path:
        args.model_path = os.path.join(base, 'output', 'best_model.pth')
    if not args.output_dir:
        args.output_dir = os.path.join(base, 'output', 'gradcam')
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model_path, device)
    gcam = GradCAM(model, model.features[-1])

    preprocess = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    image_paths = find_images(args.image_dir, args.num_images)
    print(f"Processing {len(image_paths)} images...")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = 4
    rows = (len(image_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    if rows == 1:
        axes = [axes]
    axes = [ax for row_ax in axes for ax in (row_ax if hasattr(row_ax, '__len__') else [row_ax])]

    for idx, path in enumerate(image_paths):
        img = Image.open(path).convert('RGB')
        tensor = preprocess(img).unsqueeze(0).to(device)
        cam, pred_cls, probs = gcam.generate(tensor)

        cam_uint8 = (cam * 255).astype(np.uint8)
        vis = overlay_heatmap(img.resize((IMG_SIZE, IMG_SIZE)), cam_uint8)

        axes[idx].imshow(vis)
        axes[idx].set_title(f"{CLASSES[pred_cls]} ({probs[pred_cls]:.2f})", fontsize=10)
        axes[idx].axis('off')

        # also save individual
        name = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(vis).save(os.path.join(args.output_dir, f"{name}_gradcam.png"))

    for idx in range(len(image_paths), len(axes)):
        axes[idx].axis('off')

    plt.suptitle("Grad-CAM Visualizations", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "gradcam_grid.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
