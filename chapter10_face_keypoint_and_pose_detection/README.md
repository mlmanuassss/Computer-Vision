# Chapter 10: Face, Keypoint and Pose Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter10_face_keypoint_and_pose_detection/notebook.ipynb)

This folder holds the code for Chapter 10 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The notebook loads the Imagenette photographs the book uses, draws each skeleton, and shows the real keypoint heatmaps inside the model. In keeping with the chapter's section on privacy, every face it draws is pixelated.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. The pretrained Keypoint RCNN weights (227 MB) download on first use.

No training happens here, so the notebook runs in under a minute once the weights have downloaded, with or without a GPU.
