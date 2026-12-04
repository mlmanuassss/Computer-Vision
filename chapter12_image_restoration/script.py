"""Chapter 12: Image Restoration: Super Resolution and Inpainting -- code from the book, run top to bottom."""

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
import matplotlib.pyplot as plt

S = 96
def sample(X, n, seed):
    pick = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return np.stack([np.asarray(Image.fromarray(X[i]).resize((S, S), Image.LANCZOS)) for i in pick])

R_train, R_test = tensor(sample(X_all, 3500, 1)), tensor(sample(X_test, 600, 2))
print(R_train.shape, R_test.shape)

@torch.no_grad()
def in_batches(f, x, size=50):
    return torch.cat([f(x[i:i + size]) for i in range(0, len(x), size)])

def show_rows(rows, titles, size=1.3):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, img in enumerate(row.detach().cpu().permute(0, 2, 3, 1).numpy()):
            axes[r, c].imshow(np.clip(img, 0, 1))
            axes[r, c].axis("off")
        axes[r, 0].set_title(titles[r], fontsize=8, loc="left")
    plt.show()


# Making Small Images Sharp

def shrink_then_enlarge(x, factor=2):
    low = F.interpolate(x, scale_factor=1 / factor, mode='bilinear',
                        align_corners=False, recompute_scale_factor=True)
    return F.interpolate(low, size=x.shape[-2:], mode='bilinear', align_corners=False)

def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(True))

class Sharpener(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 48), conv(48, 48), conv(48, 48), conv(48, 48),
                                 nn.Conv2d(48, 3, 3, padding=1))

    def forward(self, x):
        return (x + self.net(x)).clamp(0, 1)

torch.manual_seed(0)
model = Sharpener().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for p in range(1, 10):
    order = torch.randperm(len(R_train))
    for i in range(0, len(order), 32):
        sharp = R_train[order[i:i + 32]]
        blurry = shrink_then_enlarge(sharp)   # make a degraded copy
        out = model(blurry)                   # network's attempt to restore
        loss = ((out - sharp) ** 2).mean()    # match the real sharp image
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"pass {p}  loss {loss.item():.5f}")

model.eval()
with torch.no_grad():
    show_rows([shrink_then_enlarge(R_test[:6]), model(shrink_then_enlarge(R_test[:6])), R_test[:6]],
              ["blurry input", "network", "true sharp image"])


# How Much Can Be Recovered

def psnr_of(restored, true):
    mse = ((restored - true) ** 2).mean().item()
    return 10 * np.log10(1.0 / mse)

for factor in (2, 3, 4):
    print(f"shrunk {factor}x   {psnr_of(shrink_then_enlarge(R_test, factor), R_test):.2f} dB")


# Measuring Image Quality

import numpy as np
restored, true = shrink_then_enlarge(R_test).cpu().numpy(), R_test.cpu().numpy()
mse = ((restored - true) ** 2).mean()
psnr = 10 * np.log10(1.0 / mse)      # higher is better, in decibels
print(round(psnr, 2))

sharpened = in_batches(lambda x: model(shrink_then_enlarge(x)), R_test)
print(f"plain enlargement   {psnr_of(shrink_then_enlarge(R_test), R_test):.2f}")
print(f"network             {psnr_of(sharpened, R_test):.2f}")


# Sharper or Truer: the Loss Decides


# Filling in Missing Pieces

def cut_hole(x, m=22):
    holed, a = x.clone(), (S - m) // 2
    holed[:, :, a:a + m, a:a + m] = 0.0
    mask = torch.zeros(len(x), 1, S, S, device=x.device)
    mask[:, :, a:a + m, a:a + m] = 1.0
    return holed, mask

class Filler(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = conv(4, 32), conv(32, 64), conv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), conv(128, 64)
        self.u1, self.d1 = nn.ConvTranspose2d(64, 32, 2, 2), conv(64, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        v2 = self.d2(torch.cat([self.u2(c3), c2], 1))
        v1 = self.d1(torch.cat([self.u1(v2), c1], 1))
        return torch.sigmoid(self.out(v1))

torch.manual_seed(0)
filler = Filler().to(device)
optimizer = torch.optim.Adam(filler.parameters(), lr=1e-3)
for p in range(1, 7):
    order = torch.randperm(len(R_train))
    for i in range(0, len(order), 32):
        true = R_train[order[i:i + 32]]
        holed, mask = cut_hole(true)
        loss = F.mse_loss(filler(torch.cat([holed, mask], 1)), true)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"pass {p}  loss {loss.item():.5f}")

filler.eval()
holed, mask = cut_hole(R_test)
filled = in_batches(filler, torch.cat([holed, mask], 1))
filled = holed + mask * filled            # keep the known pixels, paint only the hole
hole = mask.bool().expand_as(R_test)
print(f"PSNR inside the hole: {10 * np.log10(1 / ((filled[hole] - R_test[hole]) ** 2).mean().item()):.2f} dB")
show_rows([holed[:6], filled[:6], R_test[:6]], ["with a hole", "network's fill", "original"])


# When Restoration Invents Details
