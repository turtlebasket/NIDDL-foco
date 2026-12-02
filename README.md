![GitHub repo size](https://img.shields.io/github/repo-size/shiveshc/NIDDL)
![GitHub release (latest by date)](https://img.shields.io/github/v/release/shiveshc/NIDDL)
![Python version](https://img.shields.io/badge/python-3.12-blue)
![visitors](https://visitor-badge.glitch.me/badge?page_id=shiveshc.NIDDL&left_color=green&right_color=red)
![GitHub](https://img.shields.io/github/license/shiveshc/NIDDL)
![Suggestions](https://img.shields.io/badge/suggestions-welcome-green)
<!-- ![GitHub all releases](https://img.shields.io/github/downloads/shiveshc/NIDDL/total) -->
![Image](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

# Datasets are available [here](https://www.kaggle.com/datasets/shiveshcgatech/fluorescence-microscopy-image-denoising-dataset)

# NIDDL - Neuro Imaging Denoising Via Deep Learning
Deep denoising pushes the limit of functional data acquisition by recovering high SNR calcium traces from low SNR videos acquired using low laser power or smaller exposure time. Thus deep denoising enables faster and longer volumetric recordings. For more details, please check our [paper](https://www.nature.com/articles/s41467-022-32886-w).

1. [Install NIDDL with uv](#installation).
2. Train or run inference with [`example.ipynb`](example.ipynb).
3. Denoise interactively with the [Vizi plugin](#vizi-plugin).

If you find our work useful, please cite
```
Chaudhary, S., Moon, S. & Lu, H. Fast, efficient, and accurate neuro-imaging denoising via supervised deep learning. Nat Commun 13, 5165 (2022). https://doi.org/10.1038/s41467-022-32886-w
```

<p align = "center"><b>Denoise whole-brain videos</b></p>
<img src = "extra/wb_denoising.gif" width=100% align="center">

<p align = "center"><b>Denoise mechanosensory neurites</b></p>
<img src = "extra/neurite_denoising.gif" width=100% align="center">

<p align = "center"><b>Recover high SNR calcium traces</b></p>
<img src = "extra/denoise_traces.png" width=100% align="center">

# Contents
1. [Installation](#installation)
2. [Additional system requirements](#additional-system-requirements)
3. [Train on new dataset](#train-on-new-dataset)
4. [Denoise calcium activity recordings](#denoise-calcium-activity-recordings)

# Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run this from the repository root.

```sh
uv sync --locked
```

uv uses Python 3.12 by default and installs the locked dependencies in `.venv`. Run the command-line scripts with `uv run python train.py --help` or `uv run python inference.py --help`.

### Vizi plugin

From the repository root, install the plugin dependencies and link the checkout into Vizi's plugin directory.

```sh
uv sync --locked --extra vizi
mkdir -p ~/.vizi/plugins
ln -s "$PWD" ~/.vizi/plugins/niddl
```

Restart Vizi and open **Tools → NIDDL Denoise**. Select a noisy TIFF and optionally a high-SNR reference TIFF. **Load Images** adds both to the panel. Use the layer checkboxes to view them. **Denoise** adds the result and saves the TIFF output beside the input in `pred_<filename>`.

Select a trained run folder containing `model_weights.pt` and `model_config.pickle`. To use the [authors’ Hourglass model](https://github.com/shiveshc/NIDDL/tree/3592ae7b3c3d5bf98f937c677ff3b117826e0e8d/test_runs/run_hourglass_wres_l1_mp1_m2D_d1_1_0) by default, place those files in `test_runs/run_hourglass_wres_l1_mp1_m2D_d1_1_0/` and leave the model field blank. **DataType** describes the image. The run folder determines which model is used.

### Notebook

```sh
uv run --locked --extra notebooks jupyter notebook
```

Open [`example.ipynb`](example.ipynb) or [`generate_synthetic_data.ipynb`](generate_synthetic_data.ipynb) and select the **Python 3 (ipykernel)** kernel. Use `uv sync --locked --all-extras` to install both workflows into the same environment.
    
# Additional system requirements

Training and inference use CUDA when PyTorch detects a compatible NVIDIA GPU, and use the CPU otherwise. For GPU training on Linux, use an NVIDIA driver compatible with the CUDA runtime in the locked PyTorch build. See the [uv guide to PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/).

# Train on new dataset
1. Start Jupyter using the [notebook instructions](#notebook).
2. Follow instructions in `example.ipynb`.

3. Structure of training data folder should be organised as below -
    ```
    data
    ├───gt_imgs
    │   ├───img_1
    │   │       z_1.tif
    │   │       z_2.tif
    │   │       ...
    │   │
    │   ├───img_2
    │   │       z_1.tif
    │   │       z_2.tif
    │   │       ...
    │   │
    │   └───img_3
    │           z_1.tif
    │           z_2.tif
    │           ...
    │
    └───noisy_imgs
        ├───img_1
        │       z_1.tif
        │       z_2.tif
        │       ...
        │
        ├───img_2
        │       z_1.tif
        │       z_2.tif
        │       ...
        │
        └───img_3
                z_1.tif
                z_2.tif
                ...
     ```

# Denoise calcium activity recordings
1. Structure of functional recording video datasets should be organised as below - 
    ```
    vid1
    └───noisy_imgs
        ├───img_1
        │       z_1.tif
        │       z_2.tif
        │       ...
        │
        ├───img_2
        │       z_1.tif
        │       z_2.tif
        │       ...
        │
        ├───img_3
        │       z_1.tif
        │       z_2.tif
        │       ...
        ...
    ```
    Here `img_1`, `img_2` etc. can correspond to individual time-points in videos.

2. Follow instruction in `example.ipynb`. 
