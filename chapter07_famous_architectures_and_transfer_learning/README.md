# Chapter 7: Famous Architectures and Transfer Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter07_famous_architectures_and_transfer_learning/notebook.ipynb)

This folder holds the code for Chapter 7 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book prints the key lines; the notebook adds the complete code for the residual against plain experiment, the frozen feature head, the EuroSAT comparison and the fine tuning run, each right after the paragraph that discusses it.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. It also downloads EuroSAT (about 90 MB) and the pretrained ResNet18 weights (45 MB). Every run is seeded, so results land close to the book's.

The whole notebook takes about 20 minutes on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
