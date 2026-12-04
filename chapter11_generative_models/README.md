# Chapter 11: Generative Models: Autoencoders, GANs and Diffusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter11_generative_models/notebook.ipynb)

This folder holds the code for Chapter 11 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book prints only the key lines of each model. The notebook fills in the complete autoencoder, denoiser, anomaly test, GAN and diffusion model, with their training loops and pictures of what each one produces.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. The diffusion model trains on simple synthetic golf balls drawn in code, as the book explains.

The whole notebook takes about 40 minutes on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
