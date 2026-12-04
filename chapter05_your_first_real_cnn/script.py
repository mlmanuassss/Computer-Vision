"""Chapter 5: Your First Real CNN -- code from the book, run top to bottom."""


# Ten Classes of Real Photographs

import torch
from torchvision.datasets import Imagenette

train_full = Imagenette("data", split="train", size="160px", download=True)
test_set = Imagenette("data", split="val", size="160px", download=True)

names = [c[0] for c in train_full.classes]
print(len(train_full), len(test_set))
print(names)

image, label = train_full[0]
print(image.size, label, train_full.classes[label][0])

import numpy as np
from PIL import Image

def prepare(img, size=128):
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)))

print(prepare(image.convert("RGB")).shape)

def build(dataset):
    X = np.stack([prepare(img.convert("RGB")) for img, _ in dataset])
    y = np.array([lab for _, lab in dataset])
    order = np.random.default_rng(0).permutation(len(y))
    return X[order], y[order]

X_all, y_all = build(train_full)
X_test, y_test = build(test_set)
print(X_all.shape, X_test.shape, X_all.dtype)

X_train, y_train = X_all[:8469], y_all[:8469]
X_val, y_val = X_all[8469:], y_all[8469:]
print(len(y_train), len(y_val), len(y_test))

def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255

print(tensor(X_train[:4]).shape)


# Building the Network Layer by Layer

import torch.nn as nn

net = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(64 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, 10))
print(sum(p.numel() for p in net.parameters()))

flat = nn.Sequential(nn.Flatten(), nn.Linear(128 * 128 * 3, 64),
                     nn.ReLU(), nn.Linear(64, 10))
print(sum(p.numel() for p in flat.parameters()))

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)


# Training and Watching the Curves

def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        right = 0
        for i in range(0, len(y), 128):
            guess = model(tensor(X[i:i + 128])).argmax(1)
            right += (guess == torch.from_numpy(y[i:i + 128])).sum().item()
    model.train()
    return right / len(y)

order = np.arange(len(y_train))
for epoch in range(1, 21):
    np.random.shuffle(order)
    for i in range(0, len(order), 64):
        batch = order[i:i + 64]
        optimizer.zero_grad()
        loss_fn(net(tensor(X_train[batch])),
                torch.from_numpy(y_train[batch])).backward()
        optimizer.step()
    print(f"pass {epoch:2d}  train {accuracy(net, X_train[:2000], y_train[:2000]):.3f}"
          f"  val {accuracy(net, X_val, y_val):.3f}")

torch.manual_seed(0)
np.random.seed(0)
flat = nn.Sequential(nn.Flatten(), nn.Linear(128 * 128 * 3, 64),
                     nn.ReLU(), nn.Linear(64, 10))
flat_optimizer = torch.optim.Adam(flat.parameters(), lr=1e-3)
flat_order = np.arange(len(y_train))
for epoch in range(1, 11):
    np.random.shuffle(flat_order)
    for i in range(0, len(flat_order), 64):
        batch = flat_order[i:i + 64]
        flat_optimizer.zero_grad()
        loss_fn(flat(tensor(X_train[batch])),
                torch.from_numpy(y_train[batch])).backward()
        flat_optimizer.step()
    print(f"pass {epoch:2d}  train {accuracy(flat, X_train[:2000], y_train[:2000]):.3f}"
          f"  val {accuracy(flat, X_val, y_val):.3f}")

print(f"no convolutions : {accuracy(flat, X_test, y_test):.3f}")
print(f"convolutions    : {accuracy(net, X_test, y_test):.3f}")


# Reading the Mistakes It Makes

scores = []
with torch.no_grad():
    net.eval()
    for i in range(0, len(y_test), 128):
        scores.append(torch.softmax(net(tensor(X_test[i:i + 128])), 1))
scores = torch.cat(scores)
predicted = scores.argmax(1).numpy()

table = np.zeros((10, 10), dtype=int)
for true, guess in zip(y_test, predicted):
    table[true, guess] += 1

confidence = scores.max(1).values.numpy()
wrong = np.where(predicted != y_test)[0]
worst = wrong[np.argsort(-confidence[wrong])][:4]
for i in worst:
    print(f"{names[y_test[i]]:<16} called {names[predicted[i]]:<16}"
          f" {confidence[i]:.3f}")
