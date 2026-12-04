"""Chapter 15: Capstone: An End to End Vision Project -- code from the book, run top to bottom."""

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
import copy
import torch.nn.functional as F
import matplotlib.pyplot as plt

def shrink(X, size=64):
    return np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.LANCZOS)) for x in X])

X_train, X_val, X_test = shrink(X_train), shrink(X_val), shrink(X_test)
print(X_train.shape, X_val.shape, X_test.shape)


# Choosing the Problem and the Measure


# Collecting and Preparing the Images

print("training pictures per class:", np.bincount(y_train))
fig, axes = plt.subplots(3, 10, figsize=(11, 3.6))
for c in range(10):
    for r, i in enumerate(np.where(y_train == c)[0][:3]):
        axes[r, c].imshow(X_train[i])
        axes[r, c].axis("off")
    axes[0, c].set_title(names[c], fontsize=7)
plt.show()


# Baselines and a First Model

def predict(net, X):
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(tensor(X[i:i + 256])).argmax(1).cpu() for i in range(0, len(X), 256)])
    net.train()
    return out.numpy()

def fit(net, passes, augment=None, lr=8e-4, batch=128, prepare=lambda x: x, seed=0):
    torch.manual_seed(seed)
    net = net.to(device)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    labels = torch.from_numpy(y_train)
    best, best_state = -1, None
    for p in range(1, passes + 1):
        order = torch.randperm(len(X_train))
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            x = tensor(X_train[b.numpy()])
            if augment is not None:
                x = augment(x)
            loss = F.cross_entropy(net(prepare(x)), labels[b].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = (predict(nn.Sequential(Lambda(prepare), net), X_val) == y_val).mean()
        if val > best:
            best, best_state = val, copy.deepcopy(net.state_dict())
        print(f"pass {p:2d}  validation {val:.3f}")
    net.load_state_dict(best_state)
    return nn.Sequential(Lambda(prepare), net).eval()

class Lambda(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)

ladder = {}
common = np.bincount(y_train).argmax()
ladder["always the common class"] = (y_test == common).mean()
pixels = fit(nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, 10)), 30, lr=1e-3, batch=256)
ladder["linear on raw pixels"] = (predict(pixels, X_test) == y_test).mean()

def cbr(i, o, stride):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.BatchNorm2d(o), nn.ReLU(True))

def make_cnn():
    return nn.Sequential(cbr(3, 32, 1), cbr(32, 64, 2), cbr(64, 128, 2), cbr(128, 128, 2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))

cnn = fit(make_cnn(), 14)
ladder["convolutional network"] = (predict(cnn, X_test) == y_test).mean()
for name, score in ladder.items():
    print(f"{name:<24} {score:.0%}")

plt.figure(figsize=(7, 2.8))
plt.barh(list(ladder)[::-1], [v * 100 for v in list(ladder.values())[::-1]], color="#2a9d8f")
for k, v in enumerate(list(ladder.values())[::-1]):
    plt.text(v * 100 + 1, k, f"{v * 100:.0f}", va="center")
plt.xlim(0, 100)
plt.xlabel("test accuracy (%)")
plt.show()


# Improving the Model and Testing Once

def augment(x, pad=6):
    if torch.rand(1) < 0.5:
        x = torch.flip(x, [3])
    x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    i, j = torch.randint(0, 2 * pad, (2,)).tolist()
    return x[:, :, i:i + 64, j:j + 64]

cnn_aug = fit(make_cnn(), 18, augment=augment)
ladder["CNN + augmentation"] = (predict(cnn_aug, X_test) == y_test).mean()
print(f"CNN + augmentation  {ladder['CNN + augmentation']:.0%}")

from torchvision import models

imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
normalise = lambda x: (x - imagenet_mean) / imagenet_std

resnet = models.resnet18(weights="IMAGENET1K_V1")
resnet.fc = nn.Linear(512, 10)
transfer = fit(resnet, 3, lr=3e-4, batch=64, prepare=normalise)
ladder["fine tuned ResNet18"] = (predict(transfer, X_test) == y_test).mean()
for name, score in ladder.items():
    print(f"{name:<24} {score:.0%}")


# Reading the Mistakes

predicted = predict(cnn_aug, X_test)
table = np.zeros((10, 10), int)
for true, guess in zip(y_test, predicted):
    table[true, guess] += 1
percent = table / table.sum(1, keepdims=True) * 100

plt.figure(figsize=(7, 6))
plt.imshow(percent, cmap="Blues")
plt.xticks(range(10), names, rotation=60, ha="right")
plt.yticks(range(10), names)
for i in range(10):
    for j in range(10):
        plt.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center",
                 color="white" if percent[i, j] > 50 else "black", fontsize=7)
plt.xlabel("predicted")
plt.ylabel("true")
plt.show()

per_class = np.diag(table) / table.sum(1)
for c in np.argsort(-per_class):
    print(f"{names[c]:<17} {per_class[c]:.0%}")


# What I Would Do Next


# Making It Small Enough to Ship

net = cnn_aug[1]
small = copy.deepcopy(net)
with torch.no_grad():
    for w in small.parameters():
        if w.dim() > 1:
            scale = w.abs().max() / 127
            w.copy_((w / scale).round().clamp(-127, 127) * scale)
params = sum(p.numel() for p in net.parameters())
print(f"32 bit  {params * 4 / 1e6:.2f} MB   test accuracy {(predict(net, X_test) == y_test).mean():.1%}")
print(f" 8 bit  {params / 1e6:.2f} MB   test accuracy {(predict(small, X_test) == y_test).mean():.1%}")


# Writing It Up
