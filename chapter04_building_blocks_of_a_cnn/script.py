"""Chapter 4: Building Blocks of a CNN -- the code from the book, run top to bottom."""


# Padding and Stride

import numpy as np

counts = np.zeros((8, 8), dtype=int)
for row in range(6):
    for col in range(6):
        counts[row:row + 3, col:col + 3] += 1
print(counts)

import torch
import torch.nn.functional as F

picture = torch.zeros(1, 1, 8, 8)
window = torch.ones(1, 1, 3, 3)
print(F.conv2d(picture, window).shape[-1])
print(F.conv2d(picture, window, padding=1).shape[-1])

small = torch.arange(1., 10.).view(1, 1, 3, 3)
print(F.pad(small, (1, 1, 1, 1))[0, 0].numpy().astype(int))

print(F.pad(small, (1, 1, 1, 1), mode="replicate")[0, 0].numpy().astype(int))

import torch.nn as nn

def out_size(size, k, padding, stride):
    return (size - k + 2 * padding) // stride + 1

for k, p, s in [(3, 0, 1), (3, 1, 1), (5, 2, 1), (3, 1, 2), (7, 3, 2)]:
    layer = nn.Conv2d(1, 1, k, padding=p, stride=s)
    print(k, p, s, out_size(32, k, p, s),
          layer(torch.zeros(1, 1, 32, 32)).shape[-1])


# Many Channels In, Many Channels Out

from skimage import data

photo = torch.tensor(data.coffee()).permute(2, 0, 1)
photo = photo.float().div(255).unsqueeze(0)
layer = nn.Conv2d(3, 8, 3, padding=1)
print(tuple(photo.shape), tuple(layer(photo).shape))

print(tuple(layer.weight.shape), tuple(layer.bias.shape))

print(layer.weight.numel() + layer.bias.numel(), 8 * 3 * 3 * 3 + 8)

torch.manual_seed(0)
one = nn.Conv2d(3, 1, 3)
patch = photo[:, :, 100:103, 200:203]
by_hand = (patch[0] * one.weight[0]).sum() + one.bias[0]
print(round(by_hand.item(), 5), round(one(patch)[0, 0, 0, 0].item(), 5))


# Pooling and Shrinking Feature Maps

fmap = torch.tensor([[1., 5., 0., 2.],
                     [3., 2., 1., 4.],
                     [0., 1., 7., 0.],
                     [2., 0., 3., 1.]]).view(1, 1, 4, 4)
print(F.max_pool2d(fmap, 2).view(2, 2).numpy().astype(int))

print(F.avg_pool2d(fmap, 2).view(2, 2).numpy())

block = torch.zeros(1, 1, 16, 16)
block[0, 0, 5:9, 5:9] = 1.0
moved = torch.roll(block, shifts=1, dims=3)
blur = torch.ones(1, 1, 3, 3) / 9
first = F.conv2d(block, blur, padding=1)
second = F.conv2d(moved, blur, padding=1)
print(int((~torch.isclose(first, second)).sum()), first.numel())

print(int((~torch.isclose(F.max_pool2d(first, 4),
                          F.max_pool2d(second, 4))).sum()),
      F.max_pool2d(first, 4).numel())

pooled = nn.Conv2d(8, 8, 3, padding=1)
strided = nn.Conv2d(8, 8, 3, padding=1, stride=2)
maps = torch.zeros(1, 8, 16, 16)
print(tuple(F.max_pool2d(pooled(maps), 2).shape),
      sum(p.numel() for p in pooled.parameters()))
print(tuple(strided(maps).shape),
      sum(p.numel() for p in strided.parameters()))


# Counting Shapes and Parameters

net = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(64 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, 10))

h = torch.zeros(1, 3, 128, 128)
for layer in net:
    h = layer(h)
    if not isinstance(layer, nn.ReLU):
        weights = sum(p.numel() for p in layer.parameters())
        print(f"{type(layer).__name__:<10} {str(list(h.shape)):<18} {weights}")

print(16 * 3 * 3 * 3 + 16, 32 * 16 * 3 * 3 + 32, 64 * 32 * 3 * 3 + 64,
      16384 * 64 + 64, 64 * 10 + 10)
print(sum(p.numel() for p in net.parameters()))


# Practice and Review

for p, s in [(0, 1), (2, 2)]:
    layer = nn.Conv2d(1, 1, 5, padding=p, stride=s)
    print(p, s, layer(torch.zeros(1, 1, 28, 28)).shape[-1])

big = np.zeros((8, 8), dtype=int)
for row in range(4):
    for col in range(4):
        big[row:row + 5, col:col + 5] += 1
print(big[0, 0], big[3:5, 3:5].min())

deeper = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(128 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 10))
print(deeper(torch.zeros(1, 3, 128, 128)).shape[-1],
      sum(p.numel() for p in deeper.parameters()))

avg_net = nn.Sequential(*[nn.AvgPool2d(2) if isinstance(m, nn.MaxPool2d) else m
                          for m in net])
print(avg_net(torch.zeros(1, 3, 128, 128)).shape[-1],
      sum(p.numel() for p in avg_net.parameters()))
