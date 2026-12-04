"""Chapter 6: Data Augmentation and Batch Normalization -- code from the book, run top to bottom."""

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
def book_net():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, 10))


# Why Vision Models Overfit So Easily


# Flips, Crops and Rotations

from torchvision.transforms import v2

augment = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomCrop(128, padding=16)])

loss_fn = nn.CrossEntropyLoss()

def train(net, passes, augment=None, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    order = np.arange(len(y_train))
    for p in range(1, passes + 1):
        np.random.shuffle(order)
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            images = tensor(X_train[batch])
            if augment is not None:
                images = augment(images)
            optimizer.zero_grad()
            loss_fn(net(images), torch.from_numpy(y_train[batch]).to(device)).backward()
            optimizer.step()
        print(f"pass {p:2d}  val {accuracy(net, X_val, y_val):.3f}")
    return net

plain_net = train(book_net(), 20)
flip_net = train(book_net(), 20, augment)
print(f"plain            : {accuracy(plain_net, X_test, y_test):.3f}")
print(f"flips and crops  : {accuracy(flip_net, X_test, y_test):.3f}")


# Colour and Lighting Changes

jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)

colour = v2.Compose([augment, jitter])
colour_net = train(book_net(), 20, colour)
print(f"plain                     : {accuracy(plain_net, X_test, y_test):.3f}")
print(f"flips and crops           : {accuracy(flip_net, X_test, y_test):.3f}")
print(f"flips, crops and colour   : {accuracy(colour_net, X_test, y_test):.3f}")


# Measuring What Augmentation Buys

plain30 = train(book_net(), 30)
aug30 = train(book_net(), 30, colour)
for name, net in [("plain", plain30), ("augmented", aug30)]:
    print(f"{name:<10} train {accuracy(net, X_train[:2000], y_train[:2000]):.3f}"
          f"  val {accuracy(net, X_val, y_val):.3f}")
print(f"plain      : {accuracy(plain30, X_test, y_test):.3f}")
print(f"augmented  : {accuracy(aug30, X_test, y_test):.3f}")


# What Goes Wrong as Networks Grow Deeper

def deep_net(n_conv, bn=False):
    layers, cin = [], 3
    for cout in (16, 32, 64):
        for _ in range(n_conv // 3):
            layers.append(nn.Conv2d(cin, cout, 3, padding=1))
            if bn:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU())
            cin = cout
        layers.append(nn.MaxPool2d(2))
    layers += [nn.Flatten(), nn.Linear(64 * 16 * 16, 64),
               nn.ReLU(), nn.Linear(64, 10)]
    return nn.Sequential(*layers)

plain6 = deep_net(6)
print(sum(p.numel() for p in plain6.parameters()))

plain6 = train(deep_net(6), 12)
print(f"three convolutions (Chapter 5) : {accuracy(plain_net, X_test, y_test):.3f}")
print(f"six convolutions               : {accuracy(plain6, X_test, y_test):.3f}")

def first_layer_gradient(bn, steps=20, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = deep_net(6, bn=bn).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    order = np.random.permutation(len(y_train))
    sizes = []
    for s in range(steps):
        batch = order[s * 64:(s + 1) * 64]
        optimizer.zero_grad()
        loss_fn(net(tensor(X_train[batch])),
                torch.from_numpy(y_train[batch]).to(device)).backward()
        sizes.append(net[0].weight.grad.abs().mean().item())
        optimizer.step()
    return float(np.mean(sizes))

grad_plain = first_layer_gradient(bn=False)
print(f"{grad_plain:.2e}")


# Batch Normalization for Images

torch.manual_seed(14)          # a fixed seed, so the printout matches the book
layer = nn.BatchNorm2d(64)
maps = torch.randn(128, 64, 16, 16) * 5 + 3
out = layer(maps)
for c in range(3):
    print(c, round(out[:, c].mean().item(), 1),
          round(out[:, c].std().item(), 1))

grad_bn = first_layer_gradient(bn=True)
print(f"plain network           : {grad_plain:.2e}")
print(f"with batch normalization: {grad_bn:.2e}")

bn6 = train(deep_net(6, bn=True), 12)
print(f"six convolutions, plain        : {accuracy(plain6, X_test, y_test):.3f}")
print(f"six convolutions, batch norm   : {accuracy(bn6, X_test, y_test):.3f}")
print(f"three convolutions (Chapter 5) : {accuracy(plain_net, X_test, y_test):.3f}")


# Deeper Is Not Always Better

depth = {}
for n in (3, 6, 12):
    depth[n] = train(deep_net(n, bn=True), 10)
for n in (3, 6, 12):
    print(f"{str(n) + ' convolutions':<16}: {accuracy(depth[n], X_test, y_test):.3f}")
