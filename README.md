# Computer Vision -- Code Companion

This repository holds the code for every chapter of *Computer Vision*, the seventh book in the [ML Manuals](https://github.com/MLManuals) series: teaching computers to see, from a single pixel to detectors, segmenters, image generators and a complete vision project of your own, every idea explained in plain English before a line of code.

Each chapter gets its own folder with a runnable Jupyter notebook and an equivalent plain Python script, so you can follow along in Colab, in Jupyter, or from the command line.

## Chapters

| # | Chapter | Open in Colab |
|---|---|---|
| 1 | [What Pictures Look Like to a Computer](chapter01_what_pictures_look_like_to_a_computer/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter01_what_pictures_look_like_to_a_computer/notebook.ipynb) |
| 2 | [Classic Image Processing: Filters and Edges](chapter02_classic_image_processing_filters_and_edges/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter02_classic_image_processing_filters_and_edges/notebook.ipynb) |
| 3 | [From Dense Networks to Convolutions](chapter03_from_dense_networks_to_convolutions/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter03_from_dense_networks_to_convolutions/notebook.ipynb) |
| 4 | [Building Blocks of a CNN](chapter04_building_blocks_of_a_cnn/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter04_building_blocks_of_a_cnn/notebook.ipynb) |
| 5 | [Your First Real CNN](chapter05_your_first_real_cnn/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter05_your_first_real_cnn/notebook.ipynb) |
| 6 | [Data Augmentation and Batch Normalization](chapter06_data_augmentation_and_batch_normalization/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter06_data_augmentation_and_batch_normalization/notebook.ipynb) |
| 7 | [Famous Architectures and Transfer Learning](chapter07_famous_architectures_and_transfer_learning/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter07_famous_architectures_and_transfer_learning/notebook.ipynb) |
| 8 | [Object Detection](chapter08_object_detection/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter08_object_detection/notebook.ipynb) |
| 9 | [Image Segmentation: Semantic and Instance](chapter09_image_segmentation/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter09_image_segmentation/notebook.ipynb) |
| 10 | [Face, Keypoint and Pose Detection](chapter10_face_keypoint_and_pose_detection/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter10_face_keypoint_and_pose_detection/notebook.ipynb) |
| 11 | [Generative Models: Autoencoders, GANs and Diffusion](chapter11_generative_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter11_generative_models/notebook.ipynb) |
| 12 | [Image Restoration: Super Resolution and Inpainting](chapter12_image_restoration/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter12_image_restoration/notebook.ipynb) |
| 13 | [Vision Transformers and Self Supervised Learning](chapter13_vision_transformers_and_self_supervised_learning/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter13_vision_transformers_and_self_supervised_learning/notebook.ipynb) |
| 14 | [Video and Efficient Models](chapter14_video_and_efficient_models/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter14_video_and_efficient_models/notebook.ipynb) |
| 15 | [Capstone: An End to End Vision Project](chapter15_capstone_an_end_to_end_vision_project/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MLManuals/Computer-Vision/blob/main/chapter15_capstone_an_end_to_end_vision_project/notebook.ipynb) |

## What's in each folder

- `notebook.ipynb` -- the chapter's code as a Jupyter notebook, with the same section headings and explanations as the book. Open the Colab badge above and it runs with nothing to install.
- `script.py` -- the same code as a plain Python script, with a comment for each section, in case you would rather run it from the command line.
- `README.md` -- what the chapter downloads and roughly how long it takes to run.

From Chapter 6 onwards the book prints only the key lines of each experiment, so that the explanation stays in front. The notebooks fill in the complete working code around those lines: the data preparation, the full training loops and every measurement the chapter reports, each placed right after the paragraph that discusses it.

## Use a GPU from Chapter 6 onwards

Chapters 1 to 4 run in seconds on any laptop, and Chapter 5 trains its first real network on the CPU, exactly as the book prints it, in about ten minutes. From Chapter 6 the notebooks train many networks on real photographs, which is far faster on a graphics card. In Colab, choose **Runtime, Change runtime type, T4 GPU** before running; the notebooks are set to ask for one, and every training cell uses it automatically when it is there. Each chapter's folder says how long it takes without one.

## Running locally instead of Colab

```
git clone https://github.com/MLManuals/Computer-Vision.git
cd Computer-Vision
pip install -r requirements.txt
jupyter notebook
```

## The data

Chapters 1 to 4 use the photographs that ship inside scikit-image, so they need no download, and every number they print matches the book exactly. From Chapter 5 onwards the photographs come from Imagenette, ten classes of real ImageNet photographs prepared by fast.ai, which each notebook downloads through torchvision (about 95 MB, once) and prepares exactly as Chapter 5 does. Chapter 7 also downloads EuroSAT, a set of satellite images, and the chapters that use pretrained networks download their weights on first use. Detection and segmentation pictures are built in code by pasting Imagenette photographs onto plain canvases, so every true box and mask is known exactly.

Every chapter is self contained. Where a chapter returns to data or a network from an earlier chapter, it rebuilds them in its own cells, so every notebook here runs on its own from top to bottom.

Training on real photographs involves random batches and, on a GPU, arithmetic that is not perfectly repeatable, so from Chapter 5 onwards your accuracies will land close to the book's rather than match them to the last decimal.

## About the book

*Computer Vision* assumes everything in *Deep Learning* and turns those networks onto pictures. It starts from what a photograph looks like to a computer and the classic filters that find edges, builds a convolutional network piece by piece and trains it on real photographs, then makes it better with augmentation, batch normalization, famous architectures and transfer learning. It goes on to object detection, segmentation, keypoints and pose, generative models from autoencoders to GANs and diffusion, image restoration, vision transformers and self supervised learning, video and efficient models, and closes with a complete end to end vision project. It is the seventh book in the ML Manuals series, after *Python for Machine Learning*, *Data Analysis with Python*, *Mathematics for Machine Learning*, *Machine Learning*, *Advanced Machine Learning* and *Deep Learning*.
