"""Chapter 14: Video and Efficient Models -- code from the book, run top to bottom."""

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
import copy, time
import cv2
import torch.nn.functional as F
import matplotlib.pyplot as plt

H, W, FRAMES = 120, 160, 12
background_photo = X_test[np.where(y_test == 4)[0][7]]
ball_photo = X_test[np.where(y_test == 8)[0][3]]
scene = np.asarray(Image.fromarray(background_photo).resize((W, H), Image.LANCZOS))
ball = np.asarray(Image.fromarray(ball_photo).resize((34, 34), Image.LANCZOS))
yy, xx = np.mgrid[:34, :34]
round_part = (xx - 17) ** 2 + (yy - 17) ** 2 <= 16 ** 2

video, true_centres = [], []
for t in range(FRAMES):
    frame = scene.copy()
    cx, cy = int(18 + t * (W - 40) / (FRAMES - 1)), int(H / 2 + 14 * np.sin(t * 0.7))
    frame[cy - 17:cy + 17, cx - 17:cx + 17][round_part] = ball[round_part]
    video.append(frame)
    true_centres.append((cx, cy))
video = np.stack(video)
print(video.shape, "frames of", H, "by", W)

fig, axes = plt.subplots(1, 6, figsize=(10, 1.6))
for ax, t in zip(axes, range(0, 12, 2)):
    ax.imshow(video[t])
    ax.set_title(f"frame {t}", fontsize=8)
    ax.axis("off")
plt.show()


# A Video Is a Stack of Frames


# Classifying One Frame at a Time

from torchvision import models

resnet = models.resnet18(weights="IMAGENET1K_V1").to(device).eval()
backbone = nn.Sequential(*list(resnet.children())[:-1], nn.Flatten())

@torch.no_grad()
def features(X):
    return torch.cat([backbone(tensor(X[i:i + 64])) for i in range(0, len(X), 64)])

torch.manual_seed(0)
head = nn.Linear(512, 10).to(device)
optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
F_train, labels = features(X_train[:2000]), torch.from_numpy(y_train[:2000]).to(device)
for _ in range(30):
    order = torch.randperm(len(F_train))
    for i in range(0, len(F_train), 64):
        b = order[i:i + 64]
        optimizer.zero_grad()
        F.cross_entropy(head(F_train[b]), labels[b]).backward()
        optimizer.step()

def classifier(frame):
    with torch.no_grad():
        return names[head(features(frame[None])).argmax().item()]

for frame in video:
    label = classifier(frame)
    print(label)


# Motion Between Frames

import cv2
frame1_gray = cv2.cvtColor(video[5], cv2.COLOR_RGB2GRAY)
frame2_gray = cv2.cvtColor(video[6], cv2.COLOR_RGB2GRAY)
flow = cv2.calcOpticalFlowFarneback(frame1_gray, frame2_gray,
                                    None, 0.5, 3, 15, 3, 5, 1.2, 0)
# flow[y, x] is the (dx, dy) that pixel moved
size, direction = cv2.cartToPolar(flow[..., 0], flow[..., 1])
hsv = np.zeros((H, W, 3), np.uint8)
hsv[..., 0], hsv[..., 1] = direction * 90 / np.pi, 255
hsv[..., 2] = cv2.normalize(size, None, 0, 255, cv2.NORM_MINMAX)
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].imshow(video[6])
axes[1].imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
for ax in axes:
    ax.axis("off")
plt.show()
print("largest movement:", round(float(size.max()), 1), "pixels")


# Following Objects Across Frames

cx, cy = true_centres[0]
template = video[0][cy - 17:cy + 17, cx - 17:cx + 17].astype(np.float32)

def best_match_near(frame, template, pos, search=22):
    best, best_score = pos, -1
    t = template - template.mean()
    for dy in range(-search, search + 1, 2):
        for dx in range(-search, search + 1, 2):
            x, y = pos[0] + dx, pos[1] + dy
            if x < 17 or y < 17 or x + 17 > W or y + 17 > H:
                continue
            patch = frame[y - 17:y + 17, x - 17:x + 17].astype(np.float32)
            a = patch - patch.mean()
            score = (a * t).sum() / (np.sqrt((a * a).sum() * (t * t).sum()) + 1e-6)
            if score > best_score:
                best, best_score = (x, y), score
    return best

first_detection = true_centres[0]
pos = first_detection
trajectory = [pos]
for frame in video[1:]:
    pos = best_match_near(frame, template, pos)   # search around last pos
    trajectory.append(pos)
error = np.mean([abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(trajectory, true_centres)])
print(f"mean tracking error: {error:.1f} pixels")

plt.figure(figsize=(5, 4))
plt.imshow(video[-1])
plt.plot(*zip(*trajectory), "o-", color="orange")
plt.axis("off")
plt.show()


# Measuring Speed and Size

def shrink(X, size):
    return np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.LANCZOS)) for x in X])

X32, X32_test = shrink(X_all, 32), shrink(X_test, 32)

def cbr(i, o, stride):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.BatchNorm2d(o), nn.ReLU(True))

def make_cnn():
    return nn.Sequential(cbr(3, 32, 1), cbr(32, 64, 2), cbr(64, 128, 2), cbr(128, 128, 2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))

def test_accuracy(net):
    net.eval()
    with torch.no_grad():
        guess = torch.cat([net(tensor(X32_test[i:i + 256])).argmax(1).cpu() for i in range(0, len(X32_test), 256)])
    return (guess.numpy() == y_test).mean()

def train(net, passes, keep_zero=None, lr=8e-4, seed=0):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    labels = torch.from_numpy(y_all)
    for p in range(passes):
        net.train()
        order = torch.randperm(len(X32))
        for i in range(0, len(order), 128):
            b = order[i:i + 128]
            loss = F.cross_entropy(net(tensor(X32[b.numpy()])), labels[b].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if keep_zero is not None:            # pruned weights stay pruned
                with torch.no_grad():
                    for w, m in keep_zero:
                        w.mul_(m)
    return net

model = train(make_cnn().to(device), 20)
print(f"test accuracy {test_accuracy(model):.1%}")

params = sum(p.numel() for p in model.parameters())
size_mb = params * 32 / 8 / 1e6        # 32 bits per weight
print(params, 'weights,', round(size_mb, 2), 'MB')

start = time.time()
model.eval()
with torch.no_grad():
    for _ in range(200):
        model(tensor(X32_test[:1]))
print(f"{(time.time() - start) / 200 * 1000:.2f} ms per picture")


# Smaller Numbers with Quantization

small = copy.deepcopy(model)
with torch.no_grad():
    for weight in small.parameters():
        if weight.dim() > 1:
            scale = weight.abs().max() / 127
            q = (weight / scale).round().clamp(-127, 127)   # now an 8 bit integer
            approx = q * scale                               # close to the original
            weight.copy_(approx)
print(f"32 bit  {params * 4 / 1e6:.2f} MB   accuracy {test_accuracy(model):.1%}")
print(f" 8 bit  {params * 1 / 1e6:.2f} MB   accuracy {test_accuracy(small):.1%}")


# Cutting Weights with Pruning

pruned = copy.deepcopy(model)
weights_only = [w for w in pruned.parameters() if w.dim() > 1]
cutoff = torch.cat([w.abs().flatten() for w in weights_only]).kthvalue(
    sum(w.numel() for w in weights_only) // 2).values
masks = []
with torch.no_grad():
    for w in weights_only:
        m = (w.abs() >= cutoff).float()
        w.mul_(m)
        masks.append((w, m))
print(f"before pruning            {test_accuracy(model):.0%}")
print(f"after pruning (no retrain) {test_accuracy(pruned):.0%}")
train(pruned, 3, keep_zero=masks, lr=3e-4)
print(f"after a short fine tune     {test_accuracy(pruned):.0%}")
zeros = sum((w == 0).sum().item() for w in weights_only) / sum(w.numel() for w in weights_only)
print(f"share of weights that are zero: {zeros:.0%}")


# Exporting a Model to Run Anywhere

example = tensor(X32_test[:1])
model.eval()
traced = torch.jit.trace(model, example)   # record the operations
traced.save('model.pt')                    # a portable, Python free file
reloaded = torch.jit.load('model.pt')
print(torch.allclose(reloaded(example), model(example)), "the saved file gives the same answer")
