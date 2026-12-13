"""Chapter 2: Classic Image Processing: Filters and Edges -- the code from the book, run top to bottom."""


# Brightness, Contrast and Histograms

import numpy as np
from PIL import Image
from skimage import data
photo = data.coffee()

gray = np.array(Image.fromarray(photo).convert("L"))
print(gray.shape, round(gray.mean(), 1))

brighter = np.clip(gray.astype(np.int16) + 60, 0, 255).astype(np.uint8)
print(round(brighter.mean(), 1))
print(round((gray == 255).mean() * 100, 1),
      round((brighter == 255).mean() * 100, 1))

punchy = np.clip((gray.astype(np.float32) - 128) * 1.5 + 128,
                 0, 255).astype(np.uint8)
print(gray.std().round(1), punchy.std().round(1))

counts, edges = np.histogram(gray, bins=8, range=(0, 256))
print(edges.astype(int))
print(counts)

dark = (gray // 3).astype(np.uint8)
print(dark.min(), dark.max())
print(np.histogram(dark, bins=8, range=(0, 256))[0])

lo, hi = dark.min(), dark.max()
stretched = ((dark.astype(np.float32) - lo) / (hi - lo) * 255).astype(np.uint8)
print(stretched.min(), stretched.max())
print(np.histogram(stretched, bins=8, range=(0, 256))[0])

print(np.unique(gray).size, np.unique(stretched).size)


# Blurring with a Sliding Window

from scipy.ndimage import correlate

speck = np.zeros((5, 5))
speck[2, 2] = 255
box = np.ones((3, 3)) / 9
print(correlate(speck, box, mode="constant").round().astype(int))

gauss = np.array([[1, 2, 1],
                  [2, 4, 2],
                  [1, 2, 1]]) / 16
print(correlate(speck, gauss, mode="constant").round().astype(int))

rng = np.random.default_rng(0)
clean = gray.astype(np.float32)
noisy = np.clip(clean + rng.normal(0, 25, clean.shape), 0, 255)

print(round(np.abs(noisy - clean).mean(), 1))
smooth = correlate(noisy, gauss, mode="nearest")
print(round(np.abs(smooth - clean).mean(), 1))

specks = clean.copy()
mask = rng.random(clean.shape)
specks[mask < 0.03] = 0
specks[mask > 0.97] = 255
print(round(np.abs(specks - clean).mean(), 1))
print(round(np.abs(correlate(specks, gauss, mode="nearest")
                   - clean).mean(), 1))

from scipy.ndimage import median_filter

fixed = median_filter(specks, size=3)
print(round(np.abs(fixed - clean).mean(), 1))


# Finding Edges with Sobel Filters

sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]])
sobel_y = sobel_x.T

square = np.zeros((8, 8))
square[2:6, 2:6] = 100
gx = correlate(square, sobel_x, mode="nearest")
print(gx.astype(int))

gy = correlate(square, sobel_y, mode="nearest")
magnitude = np.sqrt(gx**2 + gy**2)

gx = correlate(clean, sobel_x, mode="nearest")
gy = correlate(clean, sobel_y, mode="nearest")
magnitude = np.sqrt(gx**2 + gy**2)

edges = magnitude > 200
print(round(edges.mean() * 100, 1))


# Why Hand Made Filters Are Not Enough

def edge_share(img, threshold=200):
    gx = correlate(img, sobel_x, mode="nearest")
    gy = correlate(img, sobel_y, mode="nearest")
    magnitude = np.sqrt(gx**2 + gy**2)
    return round((magnitude > threshold).mean() * 100, 1)

print("original ", edge_share(clean))
print("dim light", edge_share(clean * 0.4))
print("grainy   ", edge_share(noisy))


# Practice and Review

for k in (20, 40, 60, 80):
    b = np.clip(gray.astype(np.int16) + k, 0, 255)
    print(k, round((b == 255).mean() * 100, 1))

rng2 = np.random.default_rng(1)
heavy = clean.copy()
m = rng2.random(clean.shape)
heavy[m < 0.10] = 0
heavy[m > 0.90] = 255
print(round(np.abs(heavy - clean).mean(), 1))
print(round(np.abs(correlate(heavy, gauss, mode="nearest") - clean).mean(), 1))
print(round(np.abs(median_filter(heavy, size=3) - clean).mean(), 1))

import matplotlib.pyplot as plt

gy = correlate(clean, sobel_y, mode="nearest")
print(round((np.abs(gy) > 200).mean() * 100, 1))
plt.imshow(np.abs(gy) > 200, cmap="gray_r")
plt.show()

for threshold in (70, 80, 90, 100):
    print(threshold, edge_share(clean * 0.4, threshold))
