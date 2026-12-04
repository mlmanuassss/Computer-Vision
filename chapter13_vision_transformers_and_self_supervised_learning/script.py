"""Chapter 13: Vision Transformers and Self Supervised Learning -- code from the book, run top to bottom."""

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.datasets import Imagenette

device = "cuda" if torch.cuda.is_available() else "cpu"
print("running on", device)

train_full = Imagenette("data", split="train", size="160px", download=True)
test_set = Imagenette("data", split="val", size="160px", download=True)
names = [c[0] for c in train_full.classes]

def prepare(img, size=128):
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)))

def build(dataset):
    X = np.stack([prepare(img.convert("RGB")) for img, _ in dataset])
    y = np.array([lab for _, lab in dataset])
    order = np.random.default_rng(0).permutation(len(y))
    return X[order], y[order]

X_all, y_all = build(train_full)
X_test, y_test = build(test_set)
X_train, y_train = X_all[:8469], y_all[:8469]
X_val, y_val = X_all[8469:], y_all[8469:]

def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().to(device) / 255

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        right = 0
        for i in range(0, len(y), 128):
            guess = model(tensor(X[i:i + 128])).argmax(1).cpu()
            right += (guess == torch.from_numpy(y[i:i + 128])).sum().item()
    model.train()
    return right / len(y)

print(len(y_train), len(y_val), len(y_test))
import math
import torch.nn.functional as F
import matplotlib.pyplot as plt

def shrink(X, size):
    return np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.LANCZOS)) for x in X])

X32, X32_test = shrink(X_all, 32), shrink(X_test, 32)
X64, X64_test = shrink(X_all, 64), shrink(X_test, 64)
print(X32.shape, X64.shape)

def test_accuracy(net, X, y):
    net.eval()
    with torch.no_grad():
        guess = torch.cat([net(tensor(X[i:i + 256])).argmax(1).cpu() for i in range(0, len(X), 256)])
    net.train()
    return (guess.numpy() == y).mean()

def fit(net, X, y, passes, lr=8e-4, batch=128, seed=0):
    torch.manual_seed(seed)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    labels = torch.from_numpy(y)
    for p in range(1, passes + 1):
        order = torch.randperm(len(X))
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            loss = F.cross_entropy(net(tensor(X[b.numpy()])), labels[b].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"pass {p:2d}  test {test_accuracy(net, X32_test if X.shape[1] == 32 else X64_test, y_test):.3f}")
    return net


# Cutting an Image into Patches

image = tensor(X32[:1])                                  # 1 x 3 x 32 x 32
patches = image.unfold(2, 8, 8).unfold(3, 8, 8)          # 1 x 3 x 4 x 4 x 8 x 8
patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1, 16, 3 * 8 * 8)
linear = nn.Linear(192, 96).to(device)
tokens = linear(patches)                                 # 16 embedding vectors
class_token = torch.zeros(1, 1, 96, device=device)
position_markers = torch.zeros(1, 17, 96, device=device)
tokens = torch.cat([class_token, tokens], 1) + position_markers
print(patches.shape, '->', tokens.shape)


# Attention, Explained with Patches

torch.manual_seed(0)
q, k, v = (nn.Linear(96, 96).to(device)(tokens) for _ in range(3))
weights = (q @ k.transpose(1, 2) / math.sqrt(96)).softmax(-1)
print(weights.shape, 'one row of weights per token, each row sums to', round(weights[0, 0].sum().item(), 3))


# Building a Small Vision Transformer

class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.qkv, self.proj = heads, nn.Linear(dim, dim * 3), nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(D // self.heads)).softmax(-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(B, N, D))

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

class ViT(nn.Module):
    def __init__(self, dim=96, heads=4, layers=4, patch=8, size=32):
        super().__init__()
        self.patch_embed = nn.Sequential(nn.Conv2d(3, dim, patch, patch), nn.Flatten(2))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, (size // patch) ** 2 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 10))

    def forward(self, image):
        t = self.patch_embed(image).transpose(1, 2)          # image -> tokens
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        for block in self.blocks:            # attention + small MLP
            t = block(t)
        return self.head(t[:, 0])            # read the class token

print(sum(p.numel() for p in ViT().parameters()), 'weights')


# Transformers or Convolutions

def cbr(i, o, stride):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.BatchNorm2d(o), nn.ReLU(True))

cnn = nn.Sequential(cbr(3, 32, 1), cbr(32, 64, 2), cbr(64, 128, 2), cbr(128, 128, 2),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))
cnn = fit(cnn, X32, y_all, 20)
vit = fit(ViT(), X32, y_all, 20)
print(f"convolutional network   {test_accuracy(cnn, X32_test, y_test):.0%}")
print(f"vision transformer      {test_accuracy(vit, X32_test, y_test):.0%}")


# Learning Without Labels


# Two Views of the Same Image


# Hiding Patches and Filling Them In

def hide_random_patches(x, fraction=0.5, p=8):
    n = x.shape[-1] // p
    hide = (torch.rand(len(x), 1, n, n, device=x.device) < fraction).float()
    return x * (1 - hide.repeat_interleave(p, 2).repeat_interleave(p, 3))

def grow(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 2, 2), nn.BatchNorm2d(o), nn.ReLU(True))

def encoder_net():
    return nn.Sequential(cbr(3, 32, 1), cbr(32, 64, 2), cbr(64, 128, 2), cbr(128, 128, 2))

torch.manual_seed(0)
encoder = encoder_net()
model = nn.Sequential(encoder, grow(128, 128), grow(128, 64), grow(64, 32),
                      nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid()).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for p in range(1, 11):
    order = torch.randperm(len(X64))
    for i in range(0, len(order), 128):
        image = tensor(X64[order[i:i + 128].numpy()])
        masked = hide_random_patches(image, fraction=0.5)
        out = model(masked)                    # rebuild the whole image
        loss = ((out - image) ** 2).mean()     # no labels, the image is the target
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"pass {p:2d}  loss {loss.item():.5f}")

model.eval()
with torch.no_grad():
    image = tensor(X64_test[:6])
    masked = hide_random_patches(image)
    rows = [image, masked, model(masked)]
fig, axes = plt.subplots(3, 6, figsize=(7, 3.6))
for r, row in enumerate(rows):
    for c, img in enumerate(row.cpu().permute(0, 2, 3, 1).numpy()):
        axes[r, c].imshow(img)
        axes[r, c].axis("off")
plt.show()


# Using What the Network Learned

def features(enc, X):
    enc.eval()
    with torch.no_grad():
        return torch.cat([enc(tensor(X[i:i + 256])).mean((2, 3)).cpu() for i in range(0, len(X), 256)])

def probe(enc):
    f_train, f_test = features(enc, X64), features(enc, X64_test)
    mean, std = f_train.mean(0), f_train.std(0) + 1e-6
    f_train, f_test = (f_train - mean) / std, (f_test - mean) / std
    torch.manual_seed(0)
    layer = nn.Linear(128, 10)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-2)
    labels = torch.from_numpy(y_all)
    for _ in range(60):
        order = torch.randperm(len(f_train))
        for i in range(0, len(order), 256):
            b = order[i:i + 256]
            loss = F.cross_entropy(layer(f_train[b]), labels[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return (layer(f_test).argmax(1).numpy() == y_test).mean()

torch.manual_seed(1)
random_encoder = encoder_net().to(device)
supervised = fit(nn.Sequential(encoder_net(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10)),
                 X64, y_all, 10, lr=1e-3)
print(f"random features (no training)   {probe(random_encoder):.0%}")
print(f"self supervised (no labels)     {probe(encoder):.0%}")
print(f"fully supervised (all labels)   {test_accuracy(supervised, X64_test, y_test):.0%}")
