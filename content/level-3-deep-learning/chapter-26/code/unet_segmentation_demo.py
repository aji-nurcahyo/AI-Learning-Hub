"""Chapter 26 / Track A: Minimal U-Net Semantic Segmentation (CPU-First).

Demonstrates:
1. Pixel-wise Semantic Segmentation on synthetic 32x32 images (circular foreground vs background).
2. Minimal U-Net (Encoder-Decoder with Skip Connections).
3. Shape checks across encoder, bottleneck, decoder, and output logit mask.
4. BCEWithLogits + Soft Dice Loss training on CPU.
5. Evaluation via Mask IoU and Dice Score (matching segmentation_metrics.py).
Note: U-Net performs semantic segmentation (pixel-level class labels), not instance segmentation.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_segmentation_dataset(n_samples: int = 64, size: int = 32):
    rng = np.random.default_rng(42)
    imgs, masks = [], []
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n_samples):
        cx, cy = rng.uniform(8, size - 8, size=2)
        rad = rng.uniform(4.5, 8.5)
        mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2).astype(np.float32)
        img = mask * 0.75 + rng.normal(0.1, 0.12, size=(size, size)).astype(np.float32)
        imgs.append(np.clip(img, 0.0, 1.0)[None, ...])
        masks.append(mask[None, ...])
    return torch.from_numpy(np.stack(imgs)), torch.from_numpy(np.stack(masks))


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(1, 16)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(16, 32)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ConvBlock(32 + 16, 16)
        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)           # (B, 16, H, W)
        e2 = self.enc2(self.pool(e1))  # (B, 32, H/2, W/2)
        d1 = self.up(e2)            # (B, 32, H, W)
        d1 = torch.cat([d1, e1], dim=1)  # Skip connection
        d1 = self.dec1(d1)          # (B, 16, H, W)
        return self.out_conv(d1)    # (B, 1, H, W)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def compute_iou_dice(pred_mask: np.ndarray, true_mask: np.ndarray):
    inter = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    iou = inter / max(1, union)
    dice = (2.0 * inter) / max(1, pred_mask.sum() + true_mask.sum())
    return float(iou), float(dice)


def main():
    torch.manual_seed(42)
    print("=== CHAPTER 26: MINIMAL U-NET SEMANTIC SEGMENTATION ===")
    x_all, y_all = make_segmentation_dataset(n_samples=64, size=32)
    x_train, y_train = x_all[:48], y_all[:48]
    x_test, y_test = x_all[48:], y_all[48:]

    model = TinyUNet()
    sample_out = model(x_test[:2])
    assert sample_out.shape == (2, 1, 32, 32), f"Unexpected U-Net output shape: {sample_out.shape}"
    print(f"[Shape Check PASS] Input={tuple(x_test[:2].shape)} -> Output={tuple(sample_out.shape)}")

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for epoch in range(25):
        opt.zero_grad()
        logits = model(x_train)
        loss = 0.5 * F.binary_cross_entropy_with_logits(logits, y_train) + 0.5 * soft_dice_loss(logits, y_train)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(x_test)) > 0.5).numpy()
        trues = y_test.numpy() > 0.5
        ious, dices = [], []
        for p, t in zip(preds, trues):
            iou, dice = compute_iou_dice(p[0], t[0])
            ious.append(iou)
            dices.append(dice)
    print(f"TinyUNet Test Evaluation (16 images) | Mean Mask IoU: {np.mean(ious):.4f} | Mean Dice: {np.mean(dices):.4f}")


if __name__ == "__main__":
    main()
