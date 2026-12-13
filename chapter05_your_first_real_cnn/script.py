"""Chapter 5: Your First Real CNN -- the code from the book, run top to bottom."""


# Ten Classes of Real Photographs

import torch
from torchvision.datasets import Imagenette

train_full = Imagenette("data", split="train", size="160px", download=True)
test_set = Imagenette("data", split="val", size="160px", download=True)

names = [c[0] for c in train_full.classes]
print(len(train_full), len(test_set))
print(names[:5])
print(names[5:])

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

def build(dataset, prep=prepare):
    X = np.stack([prep(img.convert("RGB")) for img, _ in dataset])
    y = np.array([lab for _, lab in dataset])
    order = np.random.default_rng(0).permutation(len(y))
    return X[order], y[order]

X_all, y_all = build(train_full)
X_test, y_test = build(test_set)
print(X_all.shape, X_test.shape, X_all.dtype)

import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for label, ax in enumerate(axes.ravel()):
    ax.imshow(X_all[y_all == label][0])
    ax.set_title(names[label])
    ax.axis("off")
plt.show()

X_train, y_train = X_all[:8469], y_all[:8469]
X_val, y_val = X_all[8469:], y_all[8469:]
print(len(y_train), len(y_val), len(y_test))

def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255

print(tensor(X_train[:4]).shape)


# Building the Network Layer by Layer

import torch.nn as nn

def make_net(size=128):
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * (size // 8) ** 2, 64), nn.ReLU(),
        nn.Linear(64, 10))

torch.manual_seed(0)
net = make_net()
print(sum(p.numel() for p in net.parameters()))

torch.manual_seed(0)
flat = nn.Sequential(nn.Flatten(), nn.Linear(128 * 128 * 3, 64),
                     nn.ReLU(), nn.Linear(64, 10))
print(sum(p.numel() for p in flat.parameters()))

loss_fn = nn.CrossEntropyLoss()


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

import copy

def fit(model, data, passes=20, show=(1, 2, 3, 5, 7, 10, 15, 20)):
    X_a, y_a, X_b, y_b = data
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    order = np.arange(len(y_a))
    history, best_val, best_state = [], 0, None
    for epoch in range(1, passes + 1):
        np.random.shuffle(order)
        for i in range(0, len(order), 64):
            batch = order[i:i + 64]
            optimizer.zero_grad()
            loss_fn(model(tensor(X_a[batch])),
                    torch.from_numpy(y_a[batch])).backward()
            optimizer.step()
        train_acc = accuracy(model, X_a[:2000], y_a[:2000])
        val_acc = accuracy(model, X_b, y_b)
        history.append((train_acc, val_acc))
        if val_acc > best_val:
            best_val, best_state = val_acc, copy.deepcopy(model.state_dict())
        if epoch in show:
            print(f"pass {epoch:2d}  train {train_acc:.3f}  val {val_acc:.3f}")
    return history, best_state

np.random.seed(0)
history, best_state = fit(net, (X_train, y_train, X_val, y_val))

np.random.seed(0)
flat_history, _ = fit(flat, (X_train, y_train, X_val, y_val), show=(20,))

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


# Practice and Review

best_net = make_net()
best_net.load_state_dict(best_state)
print(f"final weights : {accuracy(net, X_test, y_test):.3f}")
print(f"best pass     : {accuracy(best_net, X_test, y_test):.3f}")

def squash(img, size=128):
    return np.asarray(img.resize((size, size), Image.LANCZOS))

Xq_all, yq_all = build(train_full, squash)
Xq_test, yq_test = build(test_set, squash)
torch.manual_seed(0)
np.random.seed(0)
squashed = make_net()
fit(squashed, (Xq_all[:8469], yq_all[:8469], Xq_all[8469:], yq_all[8469:]),
    show=(20,))
print(f"test {accuracy(squashed, Xq_test, yq_test):.3f}")

def prepare64(img):
    return prepare(img, 64)

Xs_all, ys_all = build(train_full, prepare64)
Xs_test, ys_test = build(test_set, prepare64)
torch.manual_seed(0)
np.random.seed(0)
small = make_net(64)
fit(small, (Xs_all[:8469], ys_all[:8469], Xs_all[8469:], ys_all[8469:]),
    show=(20,))
print(f"test {accuracy(small, Xs_test, ys_test):.3f}",
      sum(p.numel() for p in small.parameters()))

pairs = sorted((table[i, j] + table[j, i], names[i], names[j])
               for i in range(10) for j in range(i + 1, 10))
for count, first, second in pairs[:3]:
    print(count, first, "and", second)

sure = confidence > 0.9
print(int(sure.sum()), len(sure))
print(round((predicted[sure] == y_test[sure]).mean(), 3),
      round((predicted[~sure] == y_test[~sure]).mean(), 3))
