"""Chapter 8: Object Detection -- code from the book, run top to bottom."""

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
def background(size, rng):
    return np.full((size, size, 3), 255, np.uint8)      # a clean white surface

def resize(photo, s):
    return np.asarray(Image.fromarray(photo).resize((s, s), Image.LANCZOS))

def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# From What to Where

def make_canvas(photo, rng, size=128):
    canvas = background(size, rng)
    s = rng.integers(32, 65)             # object between 32 and 64 pixels
    x = rng.integers(0, size - s + 1)
    y = rng.integers(0, size - s + 1)
    canvas[y:y + s, x:x + s] = resize(photo, s)
    return canvas, (x, y, x + s, y + s)

def make_set(photos, labels, n, seed):
    rng = np.random.default_rng(seed)
    C = np.zeros((n, 128, 128, 3), np.uint8)
    B = np.zeros((n, 4), np.float32)
    L = np.zeros(n, np.int64)
    for i in range(n):
        k = int(rng.integers(0, len(labels)))
        C[i], B[i] = make_canvas(photos[k], rng)
        L[i] = labels[k]
    return C, B, L

C_train, B_train, L_train = make_set(X_train, y_train, 12000, 1)
C_test, B_test, L_test = make_set(X_test, y_test, 2000, 2)
print(C_train.shape, B_train[0], names[L_train[0]])


# Describing a Box with Four Numbers


# Measuring Overlap with IoU


# Predicting One Box per Image

class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 16 * 16, 128), nn.ReLU())
        self.cls = nn.Linear(128, 10)
        self.box = nn.Linear(128, 4)

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), torch.sigmoid(self.box(h))

def centre_size(B):
    B = torch.from_numpy(B)
    return torch.stack([(B[:, 0] + B[:, 2]) / 256, (B[:, 1] + B[:, 3]) / 256,
                        (B[:, 2] - B[:, 0]) / 128, (B[:, 3] - B[:, 1]) / 128], 1)

def to_corners(p):
    p = p * 128
    return np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                     p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)

torch.manual_seed(0)
np.random.seed(0)
net = Locator().to(device)
T_train = centre_size(B_train).to(device)
ce, smooth = nn.CrossEntropyLoss(), nn.SmoothL1Loss(beta=0.05)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
order = np.arange(len(L_train))
for p in range(1, 11):
    np.random.shuffle(order)
    for i in range(0, len(order), 64):
        b = order[i:i + 64]
        cls, box = net(tensor(C_train[b]))
        loss = ce(cls, torch.from_numpy(L_train[b]).to(device)) + 5 * smooth(box, T_train[b])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    net.eval()
    with torch.no_grad():
        outs = [net(tensor(C_test[i:i + 128])) for i in range(0, len(C_test), 128)]
    net.train()
    pred_cls = torch.cat([o[0] for o in outs]).argmax(1).cpu().numpy()
    pred_box = to_corners(torch.cat([o[1] for o in outs]).cpu().numpy())
    ious = np.array([iou(pred_box[i], B_test[i]) for i in range(len(B_test))])
    print(f"pass {p:2d}  mean IoU {ious.mean():.3f}  class {(pred_cls == L_test).mean():.3f}")

for t in (0.3, 0.5, 0.7, 0.9):
    print(f"above {t} : {(ious > t).mean():.3f}")

def many_objects(photos, labels, rng, size=160, lo=32, hi=56, nmax=3):
    canvas, boxes, labs = background(size, rng), [], []
    n, tries = int(rng.integers(1, nmax + 1)), 0
    while len(boxes) < n and tries < 40:
        tries += 1
        s = int(rng.integers(lo, hi + 1))
        x, y = int(rng.integers(0, size - s + 1)), int(rng.integers(0, size - s + 1))
        if any(not (x + s <= a[0] or a[2] <= x or y + s <= a[1] or a[3] <= y) for a in boxes):
            continue
        k = int(rng.integers(0, len(photos)))
        canvas[y:y + s, x:x + s] = resize(photos[k], s)
        boxes.append((x, y, x + s, y + s))
        labs.append(int(labels[k]))
    return canvas, boxes, labs

rng = np.random.default_rng(99)
best = []
net.eval()
for _ in range(200):
    canvas, boxes, _ = many_objects(X_test, y_test, rng, size=128, lo=32, hi=48, nmax=2)
    if len(boxes) != 2:
        continue
    with torch.no_grad():
        box = to_corners(net(tensor(canvas[None]))[1].cpu().numpy())[0]
    best.append(max(iou(box, b) for b in boxes))
print(f"best IoU with two objects: {np.mean(best):.3f}")


# Many Objects, Many Boxes


# Anchors and Candidate Regions

def anchors(size=160, sizes=(32, 44, 56), stride=12):
    boxes = []
    for s in sizes:
        for y in range(0, size - s + 1, stride):
            for x in range(0, size - s + 1, stride):
                boxes.append((x, y, x + s, y + s))
    return boxes

print(len(anchors()))

ANCHORS = anchors()
rng = np.random.default_rng(1)
train_canvases = [many_objects(X_train, y_train, rng) for _ in range(2500)]
rng = np.random.default_rng(2)
test_canvases = [many_objects(X_test, y_test, rng) for _ in range(300)]
print(len(train_canvases), len(test_canvases))

best = np.array([max(iou(a, b) for a in ANCHORS)
                 for _, boxes, _ in test_canvases for b in boxes])
print(f"mean best IoU : {best.mean():.3f}")
for t in (0.5, 0.7, 0.9):
    print(f"above {t}     : {(best > t).mean():.3f}")


# Removing Duplicate Boxes

def crop(canvas, box, size=48):
    x0, y0, x1, y1 = [int(v) for v in box]
    return np.asarray(Image.fromarray(canvas[y0:y1, x0:x1]).resize((size, size), Image.LANCZOS))

rng = np.random.default_rng(5)
X_crops, y_crops = [], []
for canvas, boxes, labs in train_canvases:
    empty = []
    for a in ANCHORS:
        overlap, label = max([(iou(a, b), l) for b, l in zip(boxes, labs)])
        if overlap > 0.5:
            X_crops.append(crop(canvas, a))
            y_crops.append(label)
        elif overlap < 0.1:
            empty.append(a)
    for j in rng.choice(len(empty), size=min(8, len(empty)), replace=False):
        X_crops.append(crop(canvas, empty[j]))
        y_crops.append(10)
X_crops, y_crops = np.stack(X_crops), np.array(y_crops)
print(len(y_crops), "crops,", f"{(y_crops == 10).mean():.2f} background")

torch.manual_seed(0)
np.random.seed(0)
windows = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(64 * 6 * 6, 64), nn.ReLU(), nn.Linear(64, 11)).to(device)
optimizer = torch.optim.Adam(windows.parameters(), lr=1e-3)
order = np.arange(len(y_crops))
for p in range(1, 7):
    np.random.shuffle(order)
    for i in range(0, len(order), 128):
        b = order[i:i + 128]
        optimizer.zero_grad()
        ce(windows(tensor(X_crops[b])), torch.from_numpy(y_crops[b]).to(device)).backward()
        optimizer.step()
    print(f"pass {p}  crop accuracy {accuracy(windows, X_crops[:4000], y_crops[:4000]):.3f}")

@torch.no_grad()
def detect(canvas, threshold=0.5):
    windows.eval()
    crops = np.stack([crop(canvas, a) for a in ANCHORS])
    P = torch.cat([torch.softmax(windows(tensor(crops[i:i + 256])), 1)
                   for i in range(0, len(crops), 256)]).cpu().numpy()
    windows.train()
    label = P[:, :10].argmax(1)
    score = P[np.arange(len(P)), label]
    keep = np.where((score > threshold) & (P[:, 10] < 0.5))[0]
    return [ANCHORS[i] for i in keep], label[keep], score[keep]

rng = np.random.default_rng(42)
for _ in range(50):
    demo, demo_boxes, _ = many_objects(X_test, y_test, rng, lo=40, hi=56)
    if len(demo_boxes) == 3:
        found, found_labels, found_scores = detect(demo)
        if len(found) >= 8:
            break
print("confident windows :", len(found))

def nms(boxes, scores, threshold=0.3):
    order = np.argsort(-scores)           # best first
    keep = []
    while len(order):
        best = order[0]
        keep.append(best)
        order = np.array([i for i in order[1:]
                          if iou(boxes[best], boxes[i]) < threshold])
    return keep

def per_class_nms(boxes, labels, scores):
    keep = []
    for c in set(labels.tolist()):
        m = np.where(labels == c)[0]
        keep += [m[k] for k in nms([boxes[i] for i in m], scores[m])]
    return keep

print("after NMS :", len(per_class_nms(found, found_labels, found_scores)))


# Measuring a Detector with mAP

def mean_ap(use_nms, threshold=0.5):
    results, n_true, before, after = [], 0, 0, 0
    for canvas, boxes, labs in test_canvases:
        found, lab, sc = detect(canvas)
        before += len(found)
        if use_nms:
            k = per_class_nms(found, lab, sc)
            found, lab, sc = [found[i] for i in k], lab[k], sc[k]
        after += len(found)
        n_true += len(boxes)
        taken = set()
        for i in np.argsort(-sc):
            hit = 0
            for j, (b, l) in enumerate(zip(boxes, labs)):
                if j not in taken and l == lab[i] and iou(found[i], b) >= threshold:
                    taken.add(j)
                    hit = 1
                    break
            results.append((sc[i], hit))
    results.sort(key=lambda r: -r[0])
    tp = fp = 0
    ap = last = 0.0
    for _, hit in results:
        tp += hit
        fp += 1 - hit
        recall = tp / n_true
        ap += tp / (tp + fp) * (recall - last)
        last = recall
    return ap, before / len(test_canvases), after / len(test_canvases)

no_nms, before, _ = mean_ap(False)
with_nms, _, after = mean_ap(True)
print(f"without NMS : {no_nms:.3f}")
print(f"with NMS    : {with_nms:.3f}")
print(f"boxes per canvas: {before:.1f} before NMS, {after:.1f} after")


# Looking Once at the Whole Image


# Dividing the Image into a Grid

GRID = 8          # the output is an 8 by 8 grid of cells
NUM_CLASSES = 10
per_cell = 1 + 4 + NUM_CLASSES   # objectness, box, class scores
print(per_cell, 'numbers per cell, so', GRID * GRID * per_cell, 'in all')


# Running a Pretrained Detector

from torchvision.models.detection import ssdlite320_mobilenet_v3_large as ssdlite
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights as W

weights = W.COCO_V1
model = ssdlite(weights=weights).eval()
labels = weights.meta['categories']
print(len(labels), 'classes, for example', labels[1], labels[18], labels[8])

from torchvision.transforms.functional import to_tensor
import torch

photo = Image.open("data/imagenette2-160/val/n03417042/ILSVRC2012_val_00028190.JPEG").convert("RGB")
with torch.no_grad():
    out = model([to_tensor(photo)])[0]
keep = out['scores'] > 0.5
for box, score, c in zip(out['boxes'][keep], out['scores'][keep], out['labels'][keep]):
    print(labels[c], round(float(score), 2))

import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.imshow(photo)
for box, score, c in zip(out['boxes'][keep], out['scores'][keep], out['labels'][keep]):
    x0, y0, x1, y1 = box.tolist()
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="orange", lw=2))
    ax.text(x0, y0, f"{labels[c]} {float(score):.2f}", color="white", backgroundcolor="orange")
ax.axis("off")
plt.show()


# Training a Detector on Your Own Objects

import torch.nn as nn

def conv(i, o, stride):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(3, 32, 2), conv(32, 64, 2),
                                  conv(64, 128, 2), conv(128, 256, 2),
                                  conv(256, 256, 1))   # 128 -> 8 by 8
        self.head = nn.Conv2d(256, 5 + 10, 1)          # 15 numbers per cell
    def forward(self, x):
        return self.head(self.body(x)).permute(0, 2, 3, 1)

rng = np.random.default_rng(12)
grid_train = [many_objects(X_train, y_train, rng, size=128, lo=28, hi=52) for _ in range(6000)]
grid_test = [many_objects(X_test, y_test, rng, size=128, lo=28, hi=52) for _ in range(1500)]
G, CELL = 8, 16

def grid_target(boxes, labs):
    target = np.zeros((G, G, 5), np.float32)
    cls = np.full((G, G), -1, np.int64)
    for (x0, y0, x1, y1), l in zip(boxes, labs):
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        gx, gy = min(int(cx // CELL), G - 1), min(int(cy // CELL), G - 1)
        target[gy, gx] = [1, cx / CELL - gx, cy / CELL - gy, np.log(w / 128), np.log(h / 128)]
        cls[gy, gx] = l
    return target, cls

G_images = np.stack([c for c, _, _ in grid_train])
G_target = torch.from_numpy(np.stack([grid_target(b, l)[0] for _, b, l in grid_train]))
G_cls = torch.from_numpy(np.stack([grid_target(b, l)[1] for _, b, l in grid_train]))
print(G_images.shape, G_target.shape)

import torch.nn.functional as F

def detector_loss(pred, target, cls):
    obj = target[..., 0]                 # 1 where a cell is responsible
    loss_obj = F.binary_cross_entropy_with_logits(pred[..., 0], obj)
    m = obj > 0.5                        # the responsible cells
    loss_box = (F.mse_loss(torch.sigmoid(pred[..., 1:3])[m], target[..., 1:3][m])
                + F.mse_loss(pred[..., 3:5][m], target[..., 3:5][m]))
    loss_cls = F.cross_entropy(pred[..., 5:][m], cls[m])
    return loss_obj + 5 * loss_box + loss_cls

@torch.no_grad()
def decode(pred, threshold=0.3):
    found = []
    obj = torch.sigmoid(pred[..., 0])
    for gy in range(G):
        for gx in range(G):
            if obj[gy, gx] < threshold:
                continue
            tx, ty = torch.sigmoid(pred[gy, gx, 1:3]).tolist()
            tw, th = pred[gy, gx, 3:5].tolist()
            cx, cy = (gx + tx) * CELL, (gy + ty) * CELL
            w, h = np.exp(tw) * 128, np.exp(th) * 128
            probs = torch.softmax(pred[gy, gx, 5:], 0)
            found.append(([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                          float(obj[gy, gx] * probs.max()), int(probs.argmax())))
    found.sort(key=lambda f: -f[1])
    kept = []
    for f in found:
        if all(iou(f[0], k[0]) < 0.4 for k in kept):
            kept.append(f)
    return kept

def grid_map(net, threshold=0.5):
    net.eval()
    found = [decode(net(tensor(c[None]))[0].cpu()) for c, _, _ in grid_test]
    net.train()
    aps = []
    for k in range(10):
        results, n_true = [], 0
        for dets, (_, boxes, labs) in zip(found, grid_test):
            truth = [b for b, l in zip(boxes, labs) if l == k]
            n_true += len(truth)
            used = [False] * len(truth)
            for box, score, c in dets:
                if c != k:
                    continue
                overlaps = [0 if used[j] else iou(box, t) for j, t in enumerate(truth)]
                j = int(np.argmax(overlaps)) if truth else -1
                hit = j >= 0 and overlaps[j] >= threshold
                if hit:
                    used[j] = True
                results.append((score, hit))
        if n_true == 0:
            continue
        results.sort(key=lambda r: -r[0])
        tp = fp = 0
        points = []
        for _, hit in results:
            tp += hit
            fp += 1 - hit
            points.append((tp / n_true, tp / (tp + fp)))
        ap, last = 0.0, 0.0
        for i, (r, _) in enumerate(points):
            ap += (r - last) * max(p for _, p in points[i:])
            last = r
        aps.append(ap)
    return float(np.mean(aps))

torch.manual_seed(0)
detector = TinyDetector().to(device)
optimizer = torch.optim.Adam(detector.parameters(), lr=1e-3)
for p in range(1, 15):
    order = torch.randperm(len(G_images))
    total = 0.0
    for i in range(0, len(order), 64):
        b = order[i:i + 64]
        loss = detector_loss(detector(tensor(G_images[b.numpy()])),
                             G_target[b].to(device), G_cls[b].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(b)
    print(f"pass {p:2d}  loss {total / len(order):.3f}  mAP {grid_map(detector):.3f}")
