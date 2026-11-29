"""Chapter 28 / Track A: Vision Transformer (ViT) Fundamentals & CNN Comparison (CPU-First).

Demonstrates:
1. Image Patch Extraction & Patch Embedding (Conv2d projection).
2. Learnable Class Token [CLS] & Positional Embeddings.
3. Multi-Head Self-Attention & Transformer Encoder Block.
4. Synthetic 16x16 4-class classification (Horizontal, Vertical, Checkerboard, Diagonal).
5. Mathematical shape & parameter verification + TinyCNN vs TinyViT comparison.
Note: A tiny ViT trained on synthetic data is an educational baseline, not equivalent
to production pretrained ViTs (e.g. ViT-B/16 on ImageNet-21k).
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_synthetic_vision_dataset(n_per_class: int = 80, img_size: int = 16):
    """Generates 4 deterministic visual pattern classes (16x16 grayscale)."""
    rng = np.random.default_rng(42)
    xs, ys = [], []
    for cls_idx in range(4):
        for _ in range(n_per_class):
            img = np.zeros((1, img_size, img_size), dtype=np.float32)
            if cls_idx == 0:  # Horizontal stripes
                img[0, ::2, :] = 1.0
            elif cls_idx == 1:  # Vertical stripes
                img[0, :, ::2] = 1.0
            elif cls_idx == 2:  # Checkerboard
                for r in range(img_size):
                    for c in range(img_size):
                        if (r + c) % 2 == 0:
                            img[0, r, c] = 1.0
            else:  # Diagonal band
                for r in range(img_size):
                    for c in range(img_size):
                        if abs(r - c) <= 2:
                            img[0, r, c] = 1.0
            noise = rng.normal(0.0, 0.15, size=img.shape).astype(np.float32)
            xs.append(np.clip(img + noise, 0.0, 1.0))
            ys.append(cls_idx)
    x_arr = np.stack(xs, axis=0)
    y_arr = np.array(ys, dtype=np.int64)
    perm = rng.permutation(len(y_arr))
    return torch.from_numpy(x_arr[perm]), torch.from_numpy(y_arr[perm])


class PatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 16, patch_size: int = 4, in_ch: int = 1, embed_dim: int = 32):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, D, H/P, W/P) -> (B, N, D)
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int = 32, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )
        self.last_attn_weights = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn_out, attn_w = self.attn(x_norm, x_norm, x_norm, need_weights=True)
        self.last_attn_weights = attn_w.detach()
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self, img_size: int = 16, patch_size: int = 4, in_ch: int = 1, embed_dim: int = 32, num_heads: int = 4, num_classes: int = 4):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_ch, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)
        self.encoder = TransformerEncoderBlock(embed_dim, num_heads)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        patches = self.patch_embed(x)  # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        tokens = torch.cat((cls_tokens, patches), dim=1)  # (B, N+1, D)
        tokens = tokens + self.pos_embed
        encoded = self.encoder(tokens)
        cls_out = self.norm(encoded[:, 0])
        return self.head(cls_out)


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_eval(model: nn.Module, train_loader: DataLoader, x_test: torch.Tensor, y_test: torch.Tensor, epochs: int = 20):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    train_s = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        t1 = time.perf_counter()
        logits = model(x_test)
        infer_ms = (time.perf_counter() - t1) * 1000.0
        acc = (logits.argmax(dim=1) == y_test).float().mean().item()
    params = sum(p.numel() for p in model.parameters())
    return params, acc, train_s, infer_ms


def main():
    set_seed(42)
    print("=== CHAPTER 28: VISION TRANSFORMER (ViT) & CNN COMPARISON ===")
    x_all, y_all = make_synthetic_vision_dataset(n_per_class=80, img_size=16)
    split = int(0.75 * len(x_all))
    x_train, y_train = x_all[:split], y_all[:split]
    x_test, y_test = x_all[split:], y_all[split:]
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)

    vit = TinyViT(img_size=16, patch_size=4, in_ch=1, embed_dim=32, num_heads=4, num_classes=4)
    cnn = TinyCNN(num_classes=4)

    # Mathematical shape verification
    sample = x_test[:2]
    patches = vit.patch_embed(sample)
    out_logits = vit(sample)
    attn_w = vit.encoder.last_attn_weights
    assert patches.shape == (2, 16, 32), f"Unexpected patch shape: {patches.shape}"
    assert out_logits.shape == (2, 4), f"Unexpected output shape: {out_logits.shape}"
    assert attn_w is not None and attn_w.shape == (2, 17, 17), f"Unexpected attention shape: {attn_w.shape}"
    print(f"[Shape Check PASS] Input={tuple(sample.shape)} -> Patches={tuple(patches.shape)} -> Attn={tuple(attn_w.shape)} -> Logits={tuple(out_logits.shape)}")

    vit_params, vit_acc, vit_train_s, vit_inf_ms = train_and_eval(vit, train_loader, x_test, y_test, epochs=25)
    cnn_params, cnn_acc, cnn_train_s, cnn_inf_ms = train_and_eval(cnn, train_loader, x_test, y_test, epochs=25)

    print(f"TinyCNN | Params: {cnn_params:,} | Test Acc: {cnn_acc*100:.1f}% | Train: {cnn_train_s:.2f}s | Infer: {cnn_inf_ms:.2f}ms")
    print(f"TinyViT | Params: {vit_params:,} | Test Acc: {vit_acc*100:.1f}% | Train: {vit_train_s:.2f}s | Infer: {vit_inf_ms:.2f}ms")
    print("Note: TinyCNN has stronger spatial inductive bias on small synthetic datasets; ViT shines at larger scale.")


if __name__ == "__main__":
    main()
