# Chapter 5: Your First Real CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter05_your_first_real_cnn/notebook.ipynb)

This folder holds the code for Chapter 5 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book trains the network without convolutions the same way as the convolutional one but does not print that loop; the notebook includes it, right after the main training loop, so the comparison on the test photographs is fair.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. Training uses random batches, so your accuracies will land close to the book's rather than match them to the third decimal.

The code is exactly the book's and runs on the CPU, where the whole notebook, including the practice solutions, takes about 15 minutes (measured on four cores; the main training run is about five).
