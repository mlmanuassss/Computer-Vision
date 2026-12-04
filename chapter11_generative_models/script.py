"""Chapter 11: Generative Models: Autoencoders, GANs and Diffusion -- code from the book, run top to bottom."""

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

def shrink(X, size):
    return np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.LANCZOS)) for x in X])

held_back = np.isin(y_all, [8, 9])           # golf ball, parachute
X64 = shrink(X_all[~held_back], 64)
rng = np.random.default_rng(0)
seen = shrink(X_test[rng.choice(np.where(~np.isin(y_test, [8, 9]))[0], 400, replace=False)], 64)
unseen = shrink(X_test[rng.choice(np.where(np.isin(y_test, [8, 9]))[0], 400, replace=False)], 64)
print(X64.shape, seen.shape, unseen.shape)

def show_rows(rows, titles=None, size=1.1):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            ax = axes[r, c]
            ax.imshow(np.clip(img, 0, 1))
            ax.axis("off")
        if titles:
            axes[r, 0].set_title(titles[r], fontsize=8, loc="left")
    plt.show()

def pictures(t):
    return t.detach().cpu().permute(0, 2, 3, 1).numpy()


# Squeezing an Image into a Few Numbers

def shrink_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

def grow_block(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 2, 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class AutoEncoder(nn.Module):
    def __init__(self, code_size=512):
        super().__init__()
        self.encoder = nn.Sequential(shrink_block(3, 32), shrink_block(32, 64), shrink_block(64, 128),
                                     nn.Flatten(), nn.Linear(128 * 8 * 8, code_size))
        self.decoder = nn.Sequential(nn.Linear(code_size, 128 * 8 * 8), nn.Unflatten(1, (128, 8, 8)),
                                     grow_block(128, 64), grow_block(64, 32), grow_block(32, 16),
                                     nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = AutoEncoder().to(device)
encoder = model.encoder
image = tensor(seen[:1])
code = encoder(image)        # image is 3 by 64 by 64
print(code.shape, 'from', image.numel(), 'pixels')


# Building an Encoder and a Decoder

def train_ae(passes, noise=0.0, seed=0):
    torch.manual_seed(seed)
    model = AutoEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for p in range(1, passes + 1):
        order = torch.randperm(len(X64))
        total = 0.0
        for i in range(0, len(order), 64):
            image = tensor(X64[order[i:i + 64].numpy()])
            noisy = (image + noise * torch.randn_like(image)).clamp(0, 1)
            out = model(noisy)                       # encode then decode
            loss = ((out - image) ** 2).mean()       # match the input, no labels
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(image)
        print(f"pass {p:2d}  loss {total / len(order):.4f}")
    return model.eval()

plain_ae = train_ae(10)
with torch.no_grad():
    rebuilt = plain_ae(tensor(seen[:8]))
show_rows([seen[:8] / 255, pictures(rebuilt)], ["original", "rebuilt from 512 numbers"])


# Removing Noise from Images

denoiser = train_ae(18, noise=0.25)
clean = tensor(seen[8:16])
noisy = (clean + 0.25 * torch.randn_like(clean)).clamp(0, 1)
with torch.no_grad():
    out = denoiser(noisy)
show_rows([pictures(clean), pictures(noisy), pictures(out)], ["clean", "noisy", "denoised"])


# Spotting Unusual Images

def shuffled_patches(X, grid=4, seed=0):
    rng = np.random.default_rng(seed)
    s = X.shape[1] // grid
    out = X.copy()
    for k in range(len(X)):
        tiles = [X[k, r * s:(r + 1) * s, c * s:(c + 1) * s] for r in range(grid) for c in range(grid)]
        for j, t in enumerate(rng.permutation(len(tiles))):
            r, c = divmod(j, grid)
            out[k, r * s:(r + 1) * s, c * s:(c + 1) * s] = tiles[t]
    return out

@torch.no_grad()
def errors(X):
    x = tensor(X)
    return ((denoiser(x) - x) ** 2).mean((1, 2, 3)).cpu().numpy()

noise_pictures = np.random.default_rng(1).integers(0, 256, seen.shape, dtype=np.uint8)
print(f"ordinary photos       {errors(seen).mean():.3f}")
print(f"patches shuffled      {errors(shuffled_patches(seen)).mean():.3f}")
print(f"random noise          {errors(noise_pictures).mean():.3f}")

print(f"classes it trained on {errors(seen).mean():.3f}")
print(f"classes it never saw  {errors(unseen).mean():.3f}")


# A Forger and a Detective


# Building the Generator and Discriminator

balls = np.concatenate([X_all[y_all == 8], X_test[y_test == 8]])
balls = torch.from_numpy(shrink(balls, 32)).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
print(len(balls), "golf ball photographs")

class Reshape(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(len(x), *self.shape)

def up(i, o):       # double the size
    return nn.Sequential(nn.BatchNorm2d(i), nn.ReLU(True), nn.ConvTranspose2d(i, o, 4, 2, 1))

def down(i, o):     # halve the size
    norm = [nn.BatchNorm2d(o)] if i != 3 else []
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), *norm, nn.LeakyReLU(0.2, True))

torch.manual_seed(0)
generator = nn.Sequential(          # random vector -> image
    nn.Linear(64, 256 * 4 * 4), Reshape(256, 4, 4),
    up(256, 128), up(128, 64), up(64, 3), nn.Tanh()).to(device)

discriminator = nn.Sequential(      # image -> one number
    down(3, 64), down(64, 128), down(128, 256),
    nn.Flatten(), nn.Linear(256 * 4 * 4, 1)).to(device)
print(generator(torch.randn(2, 64, device=device)).shape)


# Training the Two Networks Together

bce = nn.BCEWithLogitsLoss()
disc, gen = discriminator, generator
opt_d = torch.optim.Adam(disc.parameters(), 2e-4, betas=(0.5, 0.999))
opt_g = torch.optim.Adam(gen.parameters(), 2e-4, betas=(0.5, 0.999))
fixed = torch.randn(8, 64, device=device)
ones, zeros = torch.full((64, 1), 0.9, device=device), torch.zeros(64, 1, device=device)
for step in range(1, 6001):
    real = balls[torch.randint(0, len(balls), (64,))]
    fake = gen(torch.randn(64, 64, device=device))

    # discriminator: real should score high, fake low
    loss_d = bce(disc(real), ones) + bce(disc(fake.detach()), zeros)
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()

    # generator: wants the discriminator to call its fakes real
    loss_g = bce(disc(fake), torch.ones(64, 1, device=device))
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()

    if step % 1500 == 0:
        print(f"step {step}  discriminator {loss_d.item():.3f}  generator {loss_g.item():.3f}")
        gen.eval()
        with torch.no_grad():
            show_rows([(pictures(gen(fixed)) + 1) / 2], [f"after {step} steps"])
        gen.train()


# Why GANs Are Hard to Train


# Adding Noise Step by Step

def synthetic_balls(n, seed=0, size=32):
    rng = np.random.default_rng(seed)
    big = size * 4
    yy, xx = np.mgrid[:big, :big]
    out = np.zeros((n, size, size, 3), np.uint8)
    for k in range(n):
        grass = np.array([rng.uniform(40, 80), rng.uniform(100, 160), rng.uniform(30, 70)])
        shade = 1 + 0.12 * (xx / big - 0.5) * rng.choice([-1, 1])
        img = grass[None, None] * shade[..., None] + rng.normal(0, 3, (big, big, 1))
        r = rng.uniform(3.5, 7) * 4
        cy, cx = rng.uniform(r, big - r, 2)
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        ball = np.array([235, 235, 235]) + rng.normal(0, 8, 3)
        light = 1 - 0.18 * np.clip(((yy - cy) + (xx - cx)) / (2 * r) + 0.5, 0, 1)
        inside = d <= r
        img[inside] = (ball[None] * light[inside][:, None])
        out[k] = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS))
    return out

grass_balls = torch.from_numpy(synthetic_balls(2400)).permute(0, 3, 1, 2).float().div(127.5).sub(1).to(device)
show_rows([(pictures(grass_balls[:8]) + 1) / 2], ["training pictures"])

T = 200
betas = torch.linspace(1e-4, 0.02, T, device=device)
keep = torch.cumprod(1 - betas, 0)
sqrt = torch.sqrt

def add_noise(image, t, noise):
    k = keep[t].view(-1, 1, 1, 1)
    # jump straight to any step t, no loop needed
    return sqrt(k) * image + sqrt(1 - k) * noise

image = grass_balls[:1].repeat(5, 1, 1, 1)
steps = torch.tensor([0, 25, 50, 100, 199], device=device)
show_rows([(pictures(add_noise(image, steps, torch.randn_like(image))) + 1) / 2], ["steps 0, 25, 50, 100, 199"])


# Learning to Remove the Noise

import math

def step_vector(t, dim=128):
    freqs = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    angles = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(angles), torch.cos(angles)], 1)

class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(i, o, 3, 1, 1), nn.Conv2d(o, o, 3, 1, 1)
        self.n1, self.n2 = nn.GroupNorm(8, o), nn.GroupNorm(8, o)
        self.time = nn.Linear(128, o)

    def forward(self, x, te):
        h = F.relu(self.n1(self.c1(x))) + self.time(te)[:, :, None, None]
        return F.relu(self.n2(self.c2(h)))

class NoiseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128))
        self.d1, self.d2, self.d3 = Block(3, 32), Block(32, 64), Block(64, 128)
        self.u2, self.u1 = Block(128 + 64, 64), Block(64 + 32, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x, t):
        te = self.time(step_vector(t))
        c1 = self.d1(x, te)
        c2 = self.d2(F.avg_pool2d(c1, 2), te)
        c3 = self.d3(F.avg_pool2d(c2, 2), te)
        u2 = self.u2(torch.cat([F.interpolate(c3, scale_factor=2), c2], 1), te)
        u1 = self.u1(torch.cat([F.interpolate(u2, scale_factor=2), c1], 1), te)
        return self.out(u1)

torch.manual_seed(0)
model = NoiseNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
random_step = lambda: torch.randint(0, T, (64,), device=device)
for it in range(1, 4001):
    image = grass_balls[torch.randint(0, len(grass_balls), (64,))]
    t = random_step()                       # pick a step
    noise = torch.randn_like(image)
    noisy = add_noise(image, t, noise)      # the forward shortcut

    predicted = model(noisy, t)             # guess the noise
    loss = ((predicted - noise) ** 2).mean()   # and it is known exactly
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if it % 500 == 0:
        print(f"step {it}  loss {loss.item():.4f}")


# Generating an Image from Pure Noise

@torch.no_grad()
def generate(n=16):
    model.eval()
    x = torch.randn(n, 3, 32, 32, device=device)
    for step in reversed(range(T)):
        t = torch.full((n,), step, device=device, dtype=torch.long)
        eps = model(x, t)
        a, k, b = 1 - betas[step], keep[step], betas[step]
        x = (x - b / sqrt(1 - k) * eps) / sqrt(a)
        if step > 0:
            x = x + sqrt(b) * torch.randn_like(x)
    return x.clamp(-1, 1)

samples = (pictures(generate(16)) + 1) / 2
show_rows([samples[:8], samples[8:]], ["new golf balls", ""])


# Why Diffusion Took Over
