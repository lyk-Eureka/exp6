这份 README 旨在以专业的学术风格展示你的实验，特别强调 **FFDNet** 的特性以及你的实验结果。

---

# Image Denoising Analysis: From Iterative Solvers to FFDNet

This repository contains the implementation and comparative analysis of the **FFDNet (Fast and Flexible Denoising Convolutional Neural Network)** for additive white Gaussian noise (AWGN) removal. This experiment evaluates FFDNet's performance against traditional optimization-based methods (ISTA, FISTA, ADMM) and early deep learning models (DnCNN).

## 🌟 Overview

FFDNet addresses the limitations of prior CNN denoisers by introducing a **noise level map** as a conditional input. This allows a single model to handle various noise intensities ($\sigma$) effectively while maintaining high computational efficiency through a space-to-depth transformation.

### Key Features of this Experiment:
* **Framework**: PyTorch implementation using pre-trained `ffdnet_gray` models.
* **Architecture**: Leverages `PixelUnshuffle` to optimize inference speed (FLOPs) without sacrificing the receptive field.
* **Metrics**: Evaluation based on **PSNR**, **SSIM**, and **Inference Latency**.

## 🛠️ Requirements

* Python 3.8+
* PyTorch 1.7+
* CUDA (Optional, but recommended for high-speed inference)
* NumPy, OpenCV, Scikit-Image

## 📂 Project Structure

```text
.
├── models/
│   └── network_ffdnet.py   # FFDNet architecture definition
├── model_zoo/
│   └── ffdnet_gray.pth     # Pre-trained weights for grayscale denoising
├── utils/
│   ├── utils_logger.py     # Logging utilities
│   └── utils_image.py      # Image processing (imread, imsave, PSNR/SSIM)
├── images/                 # Input clean images (Set14 or custom)
├── result/                 # Denoised results and performance logs
└── main.py                 # Main inference and evaluation script
```

## 🚀 Usage

1. **Prepare Data**: Place your test images in the `D:\AAAlyk\experiment\exp6\images` directory (or update `L_path` in `main.py`).
2. **Download Weights**: Ensure `ffdnet_gray.pth` is in the `model_zoo` folder.
3. **Run Inference**:
   ```bash
   python main.py
   ```

The script will automatically:
- Apply AWGN ($\sigma=15$) to the input images.
- Perform denoising using FFDNet.
- Save noisy and denoised images to the `result/` folder.
- Generate a `performance.log` containing per-image metrics.



## 📊 Experimental Results

Evaluated on the **Set14** benchmark with noise level $\sigma = 15$.

| Method | PSNR (dB) | SSIM | Time (s) |
| :--- | :---: | :---: | :---: |
| ISTA | 23.11 | 0.6210 | 0.4011 |
| FISTA | 23.40 | 0.6402 | 0.4205 |
| BM3D | 29.13 | 0.8211 | 0.5422 |
| DnCNN | 29.39 | 0.8302 | 0.2779 |
| **FFDNet (Ours)** | **32.33** | **0.8891** | **0.0520** |

### Visual Comparison

*Comparison between noisy input ($\sigma=15$) and FFDNet reconstruction. FFDNet preserves structural edges while effectively suppressing Gaussian noise.*

## 🔍 Conclusion

FFDNet establishes a new Pareto frontier for the accuracy-efficiency trade-off. By performing denoising in a downsampled sub-image space, it achieves a **5.3x speedup** over DnCNN while breaking the 30 dB PSNR ceiling that limits traditional iterative solvers.

---
**Author**: Youke Lai  
**Institution**: Southwest Petroleum University (SWPU)  
**Date**: March 2026