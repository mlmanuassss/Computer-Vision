# Chapter 6: Data Augmentation and Batch Normalization

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter06_data_augmentation_and_batch_normalization/notebook.ipynb)

This folder holds the code for Chapter 6 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book prints only the key lines of each experiment. The notebook fills in the complete working code around them, the full training function and every comparison the chapter reports, each placed right after the paragraph that discusses it.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. Every run is seeded, but arithmetic on a GPU is not perfectly repeatable, so expect results close to the book's rather than identical.

The whole notebook trains ten networks and takes a little under two hours on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
