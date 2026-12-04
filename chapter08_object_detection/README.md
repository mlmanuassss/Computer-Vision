# Chapter 8: Object Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter08_object_detection/notebook.ipynb)

This folder holds the code for Chapter 8 of *Computer Vision*, the seventh book in the
[ML Manuals](https://github.com/MLManuals/Computer-Vision) series.

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book, ready to open in Colab.
- `script.py` -- the same code as a plain Python script, in case you would rather run it from the command line.

The book prints the key lines of each detector. The notebook fills in the complete code: building the pasted canvases, training the one box localizer, the anchor and window classifier detector with NMS and mAP, the pretrained COCO detector on a real photo, and the small single stage detector trained from scratch.

The photographs come from Imagenette, ten classes of real ImageNet photographs, which the first cell downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. The pretrained detector's weights (14 MB) download on first use.

The whole notebook takes about 50 minutes on an ordinary laptop CPU (measured on two cores), and a small fraction of that on a Colab GPU, which the notebook uses automatically when one is available.
