"""Chapter 1: What Pictures Look Like to a Computer -- the code from the book, run top to bottom."""


# A Photograph Is a Grid of Numbers

import numpy as np

face = np.array([
    [ 30,  30, 220, 220, 220, 220,  30,  30],
    [ 30, 220, 220, 220, 220, 220, 220,  30],
    [220, 220,  40, 220, 220,  40, 220, 220],
    [220, 220, 220, 220, 220, 220, 220, 220],
    [220,  40, 220, 220, 220, 220,  40, 220],
    [220, 220,  40,  40,  40,  40, 220, 220],
    [ 30, 220, 220, 220, 220, 220, 220,  30],
    [ 30,  30, 220, 220, 220, 220,  30,  30]], dtype=np.uint8)
print(face.shape)
print(face.dtype)

print(face[2, 2], face[0, 3])


# Colour Channels and Image Shapes

tiny = np.zeros((2, 3, 3), dtype=np.uint8)
tiny[0, 0] = [255, 0, 0]       # red
tiny[0, 1] = [0, 255, 0]       # green
tiny[0, 2] = [0, 0, 255]       # blue
tiny[1, 0] = [255, 255, 0]     # yellow
tiny[1, 1] = [255, 255, 255]   # white
print(tiny.shape)
print(tiny[1, 0])

print(tiny[:, :, 0])

height, width = 3000, 4000
pixels = height * width
print(f"{pixels:,} pixels")
print(f"{pixels * 3:,} numbers")


# Loading and Viewing Images in Python

from skimage import data
photo = data.coffee()
print(photo.shape, photo.dtype)
print(photo.min(), photo.max())

from PIL import Image
Image.fromarray(photo).save("coffee.jpg")
loaded = np.array(Image.open("coffee.jpg"))
print(loaded.shape, loaded.dtype)

diff = np.abs(loaded.astype(int) - photo.astype(int))
print(round(diff.mean(), 2), diff.max())

import matplotlib.pyplot as plt
plt.imshow(photo)
plt.axis("off")
plt.show()

print(photo[150:152, 280:283])

gray = np.array(Image.fromarray(photo).convert("L"))
print(gray.shape)

r, g, b = photo[150, 280].astype(float)
print(round(0.299 * r + 0.587 * g + 0.114 * b, 1), gray[150, 280])

values = np.array([200, 120], dtype=np.uint8)
print(values + 100)

safe = np.clip(values.astype(np.float32) + 100, 0, 255)
print(safe)


# Turning Images into Tensors

import torch
t = torch.from_numpy(photo)
print(t.shape, t.dtype)

x = t.permute(2, 0, 1).float() / 255
print(x.shape, x.dtype)
print(round(x.min().item(), 3), round(x.max().item(), 3))

from torchvision.transforms import v2

to_tensor = v2.Compose([v2.ToImage(),
                        v2.ToDtype(torch.float32, scale=True)])
x2 = to_tensor(photo)
print(x2.shape, x2.dtype)
print(torch.allclose(x, x2))

resize = v2.Resize((224, 224))
small = resize(x2)
print(small.shape)
batch = torch.stack([small, small.flip(-1)])
print(batch.shape)

print(small.mean(dim=(1, 2)).round(decimals=3))

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
norm = (small - mean) / std
print(norm.mean(dim=(1, 2)).round(decimals=2))


# Practice and Review

letter = np.full((8, 8), 220, dtype=np.uint8)
letter[1:7, 2] = 30       # the tall stroke
letter[6, 2:6] = 30       # the foot
print(letter[6])
plt.imshow(letter, cmap="gray", vmin=0, vmax=255)
plt.show()

tiny[1, 2] = [255, 0, 255]
print(tiny[1, 2])
tiny[1, 2] = [0, 255, 255]
print(tiny[1, 2])

mine = np.array(Image.open("coffee.jpg"))
print(mine.shape, mine.size)

corner = photo[:50, :50].mean(axis=(0, 1))
cup = photo[35:75, 230:270].mean(axis=(0, 1))
print(corner.round(1), round(corner[2] / corner[0], 2))
print(cup.round(1), round(cup[2] / cup[0], 2))
