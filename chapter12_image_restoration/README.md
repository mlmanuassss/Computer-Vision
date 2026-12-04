# Chapter 12: Image Restoration: Super Resolution and Inpainting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter12_image_restoration/notebook.ipynb)

This folder holds the code for Chapter 12 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book prints the key lines; the notebook adds the complete sharpening network, its training loop, the quality measurements, and the inpainting U-Net.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does.

The whole notebook takes about 15 minutes on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
