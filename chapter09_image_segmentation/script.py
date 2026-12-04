"""Chapter 9: Image Segmentation: Semantic and Instance -- code from the book, run top to bottom."""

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
from torchvision.transforms.functional import to_tensor, normalize


# Labelling Every Pixel

from torchvision.models.segmentation import deeplabv3_resnet50 as deeplab
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights as W

photo = Image.open("data/imagenette2-160/val/n02102040/n02102040_1612.JPEG").convert("RGB")
batch = normalize(to_tensor(photo), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None]

model = deeplab(weights=W.DEFAULT).eval()
with torch.no_grad():
    out = model(batch)['out'][0]     # one score per class, at every pixel
mask = out.argmax(0)             # keep the top class at each pixel
print(out.shape, '->', mask.shape, 'classes here:', mask.unique().tolist())

import matplotlib.pyplot as plt

tint = np.array(photo).astype(float)
dog = (mask == 12).numpy()
tint[dog] = 0.5 * tint[dog] + 0.5 * np.array([255, 120, 0])
fig, axes = plt.subplots(1, 2, figsize=(6, 4))
axes[0].imshow(photo)
axes[1].imshow(tint.astype(np.uint8))
for ax in axes:
    ax.axis("off")
plt.show()


# Shrinking and Growing Feature Maps

import torch, torch.nn as nn

small = torch.zeros(1, 64, 16, 16)        # a deep, small feature map
up = nn.ConvTranspose2d(64, 32, 2, stride=2)
print(small.shape, '->', up(small).shape)


# Encoders, Decoders and the U Shape

cat = lambda a, b: torch.cat([a, b], 1)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = block(3, 16), block(16, 32), block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = block(64, 32)
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        c1 = self.enc1(x)                        # sharp, shallow
        c2 = self.enc2(self.pool(c1))
        c3 = self.enc3(self.pool(c2))            # deep, small
        u2 = self.dec2(cat(self.up3(c3), c2))    # grow, join the skip
        u1 = self.dec1(cat(self.up2(u2), c1))
        return self.out(u1)[:, 0]                # one score per pixel

print(UNet()(torch.zeros(1, 3, 96, 96)).shape)


# Measuring Masks with Dice and IoU

yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
true = (yy - 48) ** 2 + (xx - 48) ** 2 <= 38 ** 2
pred = (yy - 48) ** 2 + (xx - 52) ** 2 <= 38 ** 2
inter = (pred & true).sum()
iou  = inter / (pred | true).sum()
dice = 2 * inter / (pred.sum() + true.sum())
print('IoU', round(float(iou), 3), ' Dice', round(float(dice), 3))

def make_seg(photos, n, seed, size=96):
    rng = np.random.default_rng(seed)
    small = lambda k: np.asarray(Image.fromarray(photos[k]).resize((size, size), Image.LANCZOS))
    yy, xx = np.mgrid[:size, :size]
    X = np.zeros((n, size, size, 3), np.uint8)
    M = np.zeros((n, size, size), np.float32)
    for i in range(n):
        picture = small(rng.integers(len(photos))).copy()
        mask = np.zeros((size, size), bool)
        for _ in range(rng.integers(1, 3)):
            ry, rx = rng.uniform(18, 26, 2)
            cy, cx = rng.uniform(26, size - 26, 2)
            disc = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
            picture[disc] = small(rng.integers(len(photos)))[disc]
            mask |= disc
        X[i], M[i] = picture, mask
    return X, M

S_train, Mask_train = make_seg(X_train, 5000, 1)
S_test, Mask_test = make_seg(X_test, 1200, 2)
print(S_train.shape, f"object share {Mask_train.mean():.2f}")

import torch.nn.functional as F

def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2))
    return 1 - ((2 * inter + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)).mean()

@torch.no_grad()
def scores(net):
    net.eval()
    dice, iou = [], []
    for i in range(0, len(S_test), 128):
        pred = net(tensor(S_test[i:i + 128])) > 0
        true = torch.from_numpy(Mask_test[i:i + 128]).to(device) > 0.5
        inter = (pred & true).sum((1, 2)).float()
        dice += ((2 * inter + 1) / (pred.sum((1, 2)) + true.sum((1, 2)) + 1)).tolist()
        iou += ((inter + 1) / ((pred | true).sum((1, 2)) + 1)).tolist()
    net.train()
    return np.mean(dice), np.mean(iou)

torch.manual_seed(0)
unet = UNet().to(device)
optimizer = torch.optim.Adam(unet.parameters(), lr=1e-3)
targets = torch.from_numpy(Mask_train)
for p in range(1, 10):
    order = torch.randperm(len(S_train))
    for i in range(0, len(order), 32):
        b = order[i:i + 32]
        logits = unet(tensor(S_train[b.numpy()]))
        t = targets[b].to(device)
        loss = F.binary_cross_entropy_with_logits(logits, t) + dice_loss(logits, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    d, i_ = scores(unet)
    print(f"pass {p}  Dice {d:.3f}  IoU {i_:.3f}")

unet.eval()
with torch.no_grad():
    masks = (unet(tensor(S_test[:3])) > 0).cpu().numpy()
fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for r in range(3):
    t = Mask_test[r] > 0.5
    d = 2 * (masks[r] & t).sum() / (masks[r].sum() + t.sum())
    for c, (img, title) in enumerate([(S_test[r], "input"), (Mask_test[r], "true mask"),
                                      (masks[r], f"network, Dice {d:.2f}")]):
        axes[r, c].imshow(img, cmap="gray")
        axes[r, c].set_title(title, fontsize=8)
        axes[r, c].axis("off")
plt.show()


# Classes or Individual Objects


# Adding a Mask to a Detector


# Running a Pretrained Mask Model

from torchvision.models.detection import maskrcnn_resnet50_fpn as maskrcnn
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights as W

photo = Image.open("data/imagenette2-160/val/n03417042/n03417042_28610.JPEG").convert("RGB")
photo = photo.resize((640, 480), Image.LANCZOS)
model = maskrcnn(weights=W.DEFAULT).eval()
with torch.no_grad():
    out = model([to_tensor(photo)])[0]
keep = out['scores'] > 0.5
print(out['masks'][keep].shape, 'one soft mask per object')

names_coco = W.DEFAULT.meta['categories']
tint = np.array(photo).astype(float)
colours = [np.array([255, 120, 0]), np.array([0, 150, 255]), np.array([60, 200, 90])]
for k, (m, c) in enumerate(zip(out['masks'][keep], out['labels'][keep])):
    hard = (m[0] > 0.5).numpy()
    tint[hard] = 0.45 * tint[hard] + 0.55 * colours[k % 3]
    print(names_coco[c], round(float(out['scores'][keep][k]), 2))
plt.figure(figsize=(6, 4.5))
plt.imshow(tint.astype(np.uint8))
plt.axis("off")
plt.show()


# Choosing the Right Kind of Segmentation
