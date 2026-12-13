"""Chapter 3: From Dense Networks to Convolutions -- the code from the book, run top to bottom."""


# Feeding Pixels to a Dense Network

for side in (32, 64, 224):
    pixels = side * side * 3
    print(side, pixels, pixels * 256 + 256)

import numpy as np
import torch

picture = np.zeros((16, 16), dtype=np.float32)
picture[7:9, 2:14] = 1.0
print(picture[6:10, :8])

def make_bars(n, seed, centred=True):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, 16, 16), dtype=np.float32)
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        pos = 7 if centred else rng.integers(1, 14)
        if y[i] == 0:
            X[i, 0, pos:pos + 2, 2:14] = 1.0
        else:
            X[i, 0, 2:14, pos:pos + 2] = 1.0
    X += rng.normal(0, 0.05, X.shape).astype(np.float32)
    return torch.tensor(X), torch.tensor(y)

Xc, yc = make_bars(600, seed=0, centred=True)
Xs, ys = make_bars(400, seed=1, centred=False)
print(Xc.shape, int(yc.sum()))

import torch.nn as nn
import torch.nn.functional as F

def dense():
    return nn.Sequential(nn.Flatten(), nn.Linear(256, 64),
                         nn.ReLU(), nn.Linear(64, 2))

def train(model, X, y, epochs=60, lr=0.01):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(model(X), y).backward()
        opt.step()

def accuracy(model, X, y):
    with torch.no_grad():
        return round((model(X).argmax(1) == y).float().mean().item(), 2)

torch.manual_seed(0)
flat_net = dense()
train(flat_net, Xc, yc)
print(accuracy(flat_net, Xc, yc))


# Why Position Should Not Matter

print(accuracy(flat_net, Xc, yc), accuracy(flat_net, Xs, ys))

scores = []
for seed in range(5):
    torch.manual_seed(seed)
    net = dense()
    train(net, Xc, yc)
    scores.append(accuracy(net, Xs, ys))
print(scores, round(sum(scores) / 5, 2))

order = torch.randperm(256, generator=torch.Generator().manual_seed(3))

def shuffle(X):
    return X.reshape(len(X), 1, 256)[:, :, order].reshape(len(X), 1, 16, 16)

Xa, ya = make_bars(600, seed=7, centred=False)
Xb, yb = make_bars(400, seed=8, centred=False)
torch.manual_seed(0); plain = dense(); train(plain, Xa, ya)
torch.manual_seed(0); mixed = dense(); train(mixed, shuffle(Xa), ya)
print(accuracy(plain, Xb, yb), accuracy(mixed, shuffle(Xb), yb))


# Sharing Weights with a Kernel

from scipy.ndimage import correlate
from PIL import Image
from skimage import data

gray = np.array(Image.fromarray(data.coffee()).convert("L")).astype(np.float32)
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])

layer = nn.Conv2d(1, 1, 3, padding=1, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(sobel_x, dtype=torch.float32).view(1, 1, 3, 3))

by_layer = layer(torch.tensor(gray).view(1, 1, 400, 600)).squeeze()
by_scipy = correlate(gray, sobel_x, mode="nearest")
print(int(by_layer[150, 184]), int(by_scipy[150, 184]))

square = torch.zeros(1, 1, 8, 8)
square[0, 0, 2:5, 1:4] = 1.0
edge = torch.tensor([[-1., 0., 1.],
                     [-2., 0., 2.],
                     [-1., 0., 1.]]).view(1, 1, 3, 3)
answer = F.conv2d(square, edge)
print(answer[0, 0].numpy().astype(int))

moved = torch.roll(square, shifts=2, dims=3)
moved_answer = F.conv2d(moved, edge)
print(moved_answer[0, 0].numpy().astype(int))
print(torch.equal(moved_answer[0, 0, :, 2:], answer[0, 0, :, :-2]))

class SlidingNet(nn.Module):
    def __init__(self, filters=8):
        super().__init__()
        self.conv = nn.Conv2d(1, filters, 3, padding=1)
        self.out = nn.Linear(filters, 2)

    def forward(self, x):
        maps = F.relu(self.conv(x))
        strongest = maps.amax(dim=(2, 3))
        return self.out(strongest)

torch.manual_seed(0)
sliding = SlidingNet()
train(sliding, Xc, yc)
print(accuracy(sliding, Xc, yc), accuracy(sliding, Xs, ys))
print(sum(p.numel() for p in sliding.parameters()),
      sum(p.numel() for p in dense().parameters()))

scores = []
for seed in range(5):
    torch.manual_seed(seed)
    net = SlidingNet()
    train(net, Xc, yc)
    scores.append(accuracy(net, Xs, ys))
print(scores, round(sum(scores) / 5, 2))

torch.manual_seed(0)
conv_mixed = SlidingNet()
train(conv_mixed, shuffle(Xa), ya)
print(accuracy(conv_mixed, shuffle(Xb), yb))


# Letting the Network Learn Its Filters

class TwoFilters(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 3, padding=1, bias=False)
        self.out = nn.Linear(2, 2)

    def forward(self, x):
        return self.out(F.relu(self.conv(x)).amax(dim=(2, 3)))

torch.manual_seed(0)
learner = TwoFilters()
print(learner.conv.weight[0, 0].detach().numpy().round(2))

train(learner, Xa, ya, epochs=300, lr=0.05)
print(learner.conv.weight[0, 0].detach().numpy().round(2))
print(accuracy(learner, Xb, yb))


# Practice and Review

torch.manual_seed(0)
roomy = dense()
train(roomy, Xa, ya)
print(accuracy(roomy, Xb, yb))

torch.manual_seed(0)
one = SlidingNet(filters=1)
train(one, Xc, yc)
print(accuracy(one, Xc, yc), accuracy(one, Xs, ys))
print(sum(p.numel() for p in one.parameters()))

class KeepPosition(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.out = nn.Linear(8 * 16 * 16, 2)

    def forward(self, x):
        return self.out(nn.Flatten()(F.relu(self.conv(x))))

torch.manual_seed(0)
keeper = KeepPosition()
train(keeper, Xc, yc)
print(accuracy(keeper, Xc, yc), accuracy(keeper, Xs, ys))

print(learner.conv.weight[1, 0].detach().numpy().round(2))
torch.manual_seed(1)
again = TwoFilters()
train(again, Xa, ya, epochs=300, lr=0.05)
print(again.conv.weight[0, 0].detach().numpy().round(2))
print(again.conv.weight[1, 0].detach().numpy().round(2))
