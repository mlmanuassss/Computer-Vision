"""Chapter 10: Face, Keypoint and Pose Detection -- code from the book, run top to bottom."""

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.datasets import Imagenette
from torchvision.transforms.functional import to_tensor
import matplotlib.pyplot as plt

Imagenette("data", split="val", size="160px", download=True)
VAL = "data/imagenette2-160/val/"

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6), (0, 1), (0, 2), (1, 3), (2, 4)]

def pixelate_face(img, points, scores, blocks=6):
    face = [points[i] for i in range(5) if scores[i] > 2]
    if not face:
        return
    xs, ys = [p[0] for p in face], [p[1] for p in face]
    pad = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.8 + 6
    box = [int(max(0, min(xs) - pad)), int(max(0, min(ys) - pad * 1.1)),
           int(min(img.width, max(xs) + pad)), int(min(img.height, max(ys) + pad * 1.5))]
    if box[2] > box[0] and box[3] > box[1]:
        region = img.crop(box)
        img.paste(region.resize((blocks, blocks)).resize(region.size, Image.NEAREST), box[:2])

def show_pose(photo, out, threshold=0.9, scale=3):
    big = photo.resize((photo.width * scale, photo.height * scale), Image.LANCZOS)
    keep = out['scores'] > threshold
    people = (out['keypoints'][keep] * scale).numpy()
    point_scores = out['keypoints_scores'][keep].numpy()
    for k, s in zip(people, point_scores):
        pixelate_face(big, k, s)
    draw = ImageDraw.Draw(big)
    for k, s in zip(people, point_scores):
        for a, b in SKELETON:
            if s[a] > 2 and s[b] > 2:
                draw.line([k[a][0], k[a][1], k[b][0], k[b][1]], fill=(38, 114, 127), width=5)
        for i in range(17):
            if s[i] > 2:
                draw.ellipse([k[i][0] - 5, k[i][1] - 5, k[i][0] + 5, k[i][1] + 5], fill=(230, 140, 40))
    plt.figure(figsize=(6, 4.5))
    plt.imshow(big)
    plt.axis("off")
    plt.show()


# Finding Faces in a Photo


# Points Instead of Boxes

from torchvision.models.detection import keypointrcnn_resnet50_fpn as posenet
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights as W

photo = Image.open(VAL + "n03425413/n03425413_13100.JPEG").convert("RGB")
model = posenet(weights=W.DEFAULT).eval()
with torch.no_grad():
    out = model([to_tensor(photo)])[0]
print(out['keypoints'][0].shape, 'seventeen points, each an x, y and visibility')

show_pose(photo, out)


# Predicting Keypoints with Heatmaps

captured = {}
hook = model.roi_heads.keypoint_predictor.register_forward_hook(
    lambda module, inputs, output: captured.update(heat=output.detach()))
with torch.no_grad():
    model([to_tensor(photo)])
hook.remove()
heat = captured['heat'][0]                  # the first person
print(heat.shape, '17 heatmaps, one per keypoint')
names = W.DEFAULT.meta['keypoint_names']
fig, axes = plt.subplots(1, 3, figsize=(7, 2.6))
for ax, i in zip(axes, (0, 9, 15)):
    ax.imshow(heat[i], cmap="magma")
    ax.set_title(names[i])
    ax.axis("off")
plt.show()


# Faces, Privacy and Fairness


# A Skeleton of Joints


# One Person or Many


# Running a Pretrained Pose Model

photo = Image.open(VAL + "n03394916/n03394916_36911.JPEG").convert("RGB")
with torch.no_grad():
    out = model([to_tensor(photo)])[0]
people = out['keypoints'][out['scores'] > 0.9]
print(people.shape, 'people, each with 17 points')

show_pose(photo, out)


# Turning Poses into Useful Signals

import numpy as np
def angle(a, b, c):           # the angle at joint b, made by a-b-c
    u, v = a - b, c - b
    cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

photo = Image.open(VAL + "n03425413/n03425413_6170.JPEG").convert("RGB")
with torch.no_grad():
    points = model([to_tensor(photo)])[0]['keypoints'][0, :, :2].numpy()
hip, knee, ankle = points[11], points[13], points[15]
print(round(angle(hip, knee, ankle)), 'degrees at the knee')
