# Unsupervised Brain Tumor Anomaly Detection in MRI Images

A comparative study of **Convolutional Autoencoders (CAE)** and **Variational Autoencoders (VAE)** for reconstruction-based anomaly detection in brain MRI using PyTorch.

**Author:** Pranjal Khadka | University of Nebraska Omaha

## Overview

Supervised brain tumor detection typically requires labeled examples of both normal and abnormal MRI images. This project investigates an alternative approach: training autoencoders exclusively on no-tumor images and using reconstruction error to identify potentially abnormal images.

The main objective is to compare CAE and VAE models under a common experimental setup and investigate whether a probabilistic latent representation improves image-level anomaly detection.

Both models are evaluated on three tumor types: glioma, meningioma, and pituitary tumors. A simple image-intensity baseline is included for comparison.

## Dataset and Preprocessing

The experiments use a publicly available Brain Tumor MRI Dataset containing 7,200 two-dimensional MRI images across four classes.

Exact duplicates were identified using SHA-256 hashes of decoded grayscale pixel arrays and image dimensions. One copy per duplicate group was retained, prioritizing the original test split. This removed 322 redundant images and left 6,878 unique images before selecting the experimental splits.

### Final Data Splits

| Class | Training | Validation | Testing |
| --- | ---: | ---: | ---: |
| No tumor | 1,005 | 252 | 400 |
| Glioma | 0 | 0 | 383 |
| Meningioma | 0 | 0 | 396 |
| Pituitary tumor | 0 | 0 | 400 |
| **Total** | **1,005** | **252** | **1,579** |

Only no-tumor images are used for training and validation. Tumor images are used for test evaluation, not for model fitting or threshold selection.

Preprocessing consists of grayscale conversion, aspect-ratio-preserving resizing with bilinear interpolation, black padding to 128 × 128 pixels, and scaling pixel values to [0, 1]. No additional intensity normalization or data augmentation is applied.

## Methodology

### Model Architecture

Both models use four convolutional encoder layers, a 128-dimensional latent representation, and four transposed convolutional decoder layers. Neither model uses skip connections.

```text
Input: 1 × 128 × 128
        ↓
Conv Encoder: 32 → 64 → 128 → 256 channels
        ↓
Latent representation: 128 dimensions
        ↓
Conv Decoder: 256 → 128 → 64 → 32 → 1 channels
        ↓
Reconstructed image: 1 × 128 × 128
```

- **Convolutional Autoencoder (CAE):** Learns a deterministic latent representation and minimizes mean absolute reconstruction error (MAE).
- **Variational Autoencoder (VAE):** Learns the mean and log variance of a Gaussian latent distribution. Latent vectors are sampled during training, while the mean vector is used during validation and testing for deterministic reconstruction. The training objective combines MAE with a weighted KL-divergence term (β = 0.01).

### Training Configuration

| Parameter | Value |
| --- | --- |
| Framework | PyTorch |
| Input size | 1 × 128 × 128 |
| Latent dimension | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Epochs | 100 |
| Random seed | 42 |
| Training environment | Google Colab GPU |

The checkpoint with the lowest no-tumor validation MAE is selected for each model. The CAE contains approximately 5.59 million trainable parameters, and the VAE contains 7.69 million.

### Anomaly Scoring

The anomaly score is the mean absolute difference between the input and reconstructed image:

$$
s(x)=\frac{1}{N}\sum_{i=1}^{N}|x_i-\hat{x}_i|
$$

The decision threshold is the 95th percentile of reconstruction errors from no-tumor validation images. Images with scores above this threshold are classified as anomalous.

For comparison, the intensity baseline measures the absolute deviation of an image's mean intensity from the median mean intensity of the no-tumor validation set.

## Results

### Overall Anomaly Detection Performance

| Metric | CAE | VAE | Intensity baseline |
| --- | ---: | ---: | ---: |
| AUROC | **0.8726** | 0.8410 | 0.5243 |
| Average precision | **0.9329** | 0.9242 | 0.7301 |
| Accuracy | 0.3300 | **0.3642** | 0.2533 |
| Balanced accuracy | 0.5464 | **0.5684** | 0.4694 |
| Precision | 0.9549 | **0.9630** | 0.5000 |
| Sensitivity | 0.1077 | **0.1544** | 0.0314 |
| Specificity | **0.9850** | 0.9825 | 0.9075 |
| F1-score | 0.1936 | **0.2661** | 0.0591 |


<p align="center">
  <img src="evaluation_outputs/figures/roc_comparison.png" width="100%" alt="Architecture">
  <em>ROC curves</em>
</p>


<p align="center">
  <img src="evaluation_outputs/figures/precision_recall_comparison.png">
  <em>Precision-recall curves</em>
</p>


The CAE achieved the highest AUROC (0.8726), indicating better overall anomaly ranking. However, both models showed low sensitivity at the thresholds derived from no-tumor validation images. Out of 1,179 tumor images, the CAE detected 127 and the VAE detected 182.

### Reconstruction Error Analysis

| Image class | CAE mean MAE | VAE mean MAE |
| --- | ---: | ---: |
| No tumor | 0.034954 | 0.039265 |
| All tumors | 0.064514 | 0.066350 |
| Glioma | 0.054712 | 0.056014 |
| Meningioma | 0.069163 | 0.070552 |
| Pituitary tumor | 0.069299 | 0.072088 |

Compared with no-tumor images, tumor images produced approximately **84.6% higher mean reconstruction error for the CAE** and **69.0% higher for the VAE**. However, the distributions overlap considerably.

### Tumor-Specific Performance

Each tumor type is evaluated against the same 400 no-tumor test images.

| Tumor type | CAE AUROC | VAE AUROC | Intensity baseline AUROC |
| --- | ---: | ---: | ---: |
| Glioma | **0.7995** | 0.7462 | 0.6578 |
| Meningioma | **0.8934** | 0.8650 | 0.5661 |
| Pituitary tumor | **0.9220** | 0.9082 | 0.3550 |

Both models rank pituitary tumor images most effectively and glioma images least effectively.

### Qualitative Results

<p align="center">
  <img src="evaluation_outputs/figures/qualitative_reconstruction_comparison.png" width="100%" alt="Architecture">
  <em>Original MRI images, CAE and VAE reconstructions, and absolute error maps</em>
</p>

The reconstructions preserve the overall brain structure but lose finer anatomical details. Absolute error maps highlight differences between the original and reconstructed images, including anatomical boundaries and high-contrast regions. These maps are not validated tumor segmentation masks.

## Repository Structure

| Notebook | Purpose |
| --- | --- |
| `data_exploration.ipynb` | Dataset analysis, duplicate detection, and train/validation/test split generation |
| `train_autoencoder.ipynb` | CAE implementation, training, validation, and checkpoint saving |
| `train_vae.ipynb` | VAE implementation, training, validation, and checkpoint saving |
| `evaluation.ipynb` | Model comparison, anomaly scoring, ROC and PR curves, confusion matrices, tumor-specific analysis, and reconstruction visualizations |

## Installation

```bash
git clone https://github.com/pranzalkhadka/Brain-Tumor-Anomaly-Detection.git
cd Brain-Tumor-Anomaly-Detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
