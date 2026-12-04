"""Chapter 7: Famous Architectures and Transfer Learning -- code from the book, run top to bottom."""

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
import torch.nn.functional as F
loss_fn = nn.CrossEntropyLoss()


# LeNet and AlexNet

lenet = nn.Sequential(
    nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
    nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
    nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.Tanh(),
    nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10))
print(sum(p.numel() for p in lenet.parameters()))

from torchvision import models

alexnet = models.alexnet(weights=None)
print(sum(p.numel() for p in alexnet.parameters()))

conv_part = sum(p.numel() for m in alexnet.features
                for p in m.parameters())
dense_part = sum(p.numel() for m in alexnet.classifier
                 for p in m.parameters())
print(conv_part, dense_part,
      round(dense_part / (conv_part + dense_part) * 100, 1))


# VGG and the Power of Small Kernels

small = nn.Conv2d(64, 64, 3, padding=1)
large = nn.Conv2d(64, 64, 5, padding=2)
maps = torch.zeros(1, 64, 16, 16)
print(tuple(small(small(maps)).shape), tuple(large(maps).shape))
print(sum(p.numel() for p in small.parameters()) * 2,
      sum(p.numel() for p in large.parameters()))

vgg = models.vgg16(weights=None)
conv_part = sum(p.numel() for m in vgg.features for p in m.parameters())
dense_part = sum(p.numel() for m in vgg.classifier
                 for p in m.parameters())
print(round(conv_part / 1e6, 1), round(dense_part / 1e6, 1),
      round(dense_part / (conv_part + dense_part) * 100, 1))


# ResNet and Skip Connections

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(x + h)

class PlainBlock(ResidualBlock):
    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(h)))

def stacked(depth, Block):
    pairs = (depth - 3) // 6
    layers = [nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32),
              nn.ReLU(), nn.MaxPool2d(2)]                      # 128 -> 32
    layers += [Block(32) for _ in range(pairs)]
    layers += [nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
               nn.ReLU(), nn.MaxPool2d(2)]                     # 32 -> 16
    layers += [Block(64) for _ in range(pairs)]
    layers += [nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64),
               nn.ReLU(), nn.MaxPool2d(2)]                     # 16 -> 8
    layers += [Block(64) for _ in range(pairs)]
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10)]
    return nn.Sequential(*layers)

def train(net, passes, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    order = np.arange(len(y_train))
    for p in range(1, passes + 1):
        np.random.shuffle(order)
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            optimizer.zero_grad()
            loss_fn(net(tensor(X_train[batch])),
                    torch.from_numpy(y_train[batch]).to(device)).backward()
            optimizer.step()
        print(f"pass {p}  val {accuracy(net, X_val, y_val):.3f}")
    return net

def compare(depth, passes=6):
    for label, Block in (("plain blocks", PlainBlock), ("residual blocks", ResidualBlock)):
        torch.manual_seed(0)
        net = train(stacked(depth, Block), passes)
        weights = sum(p.numel() for p in net.parameters())
        name = f"{label}, {depth} conv"
        print(f"{name:<{len(f'residual blocks, {depth} conv') + 1}}test "
              f"{accuracy(net, X_test, y_test):.3f}   weights {weights:,}")

compare(9)

compare(21)

resnet = models.resnet18(weights=None)
total = sum(p.numel() for p in resnet.parameters())
head = sum(p.numel() for p in resnet.fc.parameters())
print(round(total / 1e6, 1), round(head / 1e6, 2),
      round(head / total * 100, 1))

for name in ("resnet50", "resnet152"):
    model = getattr(models, name)(weights=None)
    convs = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
    print(name, convs, round(sum(p.numel()
          for p in model.parameters()) / 1e6, 1))


# Choosing an Architecture Today


# What a Pretrained Network Already Knows

from torchvision import models

resnet = models.resnet18(weights="IMAGENET1K_V1")
print(sum(p.numel() for p in resnet.parameters()))

resnet = resnet.to(device)


# Using a Network as a Feature Extractor

import torch.nn as nn

backbone = nn.Sequential(*list(resnet.children())[:-1], nn.Flatten())
backbone.eval()
features = backbone(tensor(X_train[:1]))
print(features.shape)

head = nn.Linear(512, 10)
print(sum(p.numel() for p in head.parameters()))

loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def features(X):
    return torch.cat([backbone(tensor(X[i:i + 64])) for i in range(0, len(X), 64)]).cpu()

def linear_head(F_train, y_tr, F_test, y_te, passes=30, seed=0):
    torch.manual_seed(seed)
    head = nn.Linear(F_train.shape[1], 10)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    targets = torch.from_numpy(y_tr)
    for _ in range(passes):
        order = torch.randperm(len(targets))
        for i in range(0, len(targets), 64):
            b = order[i:i + 64]
            optimizer.zero_grad()
            loss_fn(head(F_train[b]), targets[b]).backward()
            optimizer.step()
    with torch.no_grad():
        return (head(F_test).argmax(1).numpy() == y_te).mean()

F_train, F_test = features(X_train[:2000]), features(X_test[:2000])
print("your own CNN from Chapter 5 : 0.603")
print(f"borrowed features, head only: {linear_head(F_train, y_train[:2000], F_test, y_test[:2000]):.3f}")


# Getting the Most from a Small Dataset

from torchvision.datasets import EuroSAT
euro = EuroSAT("data", download=True)
print(len(euro), [euro.classes[i] for i in (1, 3, 7)])

rng = np.random.default_rng(0)
shuffled = rng.permutation(len(euro))

def grab(index):
    X = np.stack([np.asarray(euro[i][0].convert("RGB").resize((128, 128), Image.LANCZOS))
                  for i in index])
    y = np.array([euro[i][1] for i in index])
    return X, y

Xe_train, ye_train = grab(shuffled[:3000])
Xe_test, ye_test = grab(shuffled[3000:5000])
Fe_train, Fe_test = features(Xe_train), features(Xe_test)

def book_net():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, 10))

def from_scratch(keep, passes=15):
    torch.manual_seed(0)
    np.random.seed(0)
    net = book_net().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(passes):
        order = np.random.permutation(keep)
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            optimizer.zero_grad()
            loss_fn(net(tensor(Xe_train[b])),
                    torch.from_numpy(ye_train[b]).to(device)).backward()
            optimizer.step()
    return accuracy(net, Xe_test, ye_test)

print("per class   borrowed features   from scratch")
for per in (10, 50, 200):
    keep = np.concatenate([np.where(ye_train == c)[0][:per] for c in range(10)])
    borrowed = linear_head(Fe_train[keep], ye_train[keep], Fe_test, ye_test)
    print(f"{per:5d}           {borrowed:.3f}              {from_scratch(keep):.3f}")


# Fine Tuning the Top Layers

ft = models.resnet18(weights="IMAGENET1K_V1")
ft.fc = nn.Linear(512, 10)
for p in ft.parameters():
    p.requires_grad = False
for p in list(ft.layer4.parameters()) + list(ft.fc.parameters()):
    p.requires_grad = True
optimizer = torch.optim.Adam(
    [p for p in ft.parameters() if p.requires_grad], lr=1e-4)

keep = np.concatenate([np.where(ye_train == c)[0][:200] for c in range(10)])
frozen = linear_head(Fe_train[keep], ye_train[keep], Fe_test, ye_test)
torch.manual_seed(0)
np.random.seed(0)
ft = ft.to(device)
for p in range(3):
    ft.train()
    order = np.random.permutation(keep)
    for i in range(0, len(order), 32):
        b = order[i:i + 32]
        optimizer.zero_grad()
        loss_fn(ft(tensor(Xe_train[b])), torch.from_numpy(ye_train[b]).to(device)).backward()
        optimizer.step()
    print("fine tuning pass", p + 1)
print(f"frozen features, head only : {frozen:.3f}")
print(f"fine tuned top block       : {accuracy(ft, Xe_test, ye_test):.3f}")
