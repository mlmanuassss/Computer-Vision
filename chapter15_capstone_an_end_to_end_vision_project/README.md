# Chapter 15: Capstone: An End to End Vision Project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter15_capstone_an_end_to_end_vision_project/notebook.ipynb)

This folder holds the code for Chapter 15 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The capstone prints no code in the book, because its subject is the order of the work rather than a new technique. The notebook carries out the whole project: the data check, the baselines, the convolutional network with and without augmentation, the fine tuned ResNet18, the confusion matrix and per class accuracy, and an 8 bit version for shipping. In line with the chapter, every model keeps the weights from its best validation pass and is scored on the test set once, so your numbers can land a point or two away from the book's.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. The pretrained ResNet18 weights (45 MB) download on first use.

The whole notebook takes about 15 minutes on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
