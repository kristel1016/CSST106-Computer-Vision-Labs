---
title: CSST106 Computer Vision Labs
emoji: 👁️
colorFrom: pink
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# CSST 106 — Perception & Computer Vision  
## Laboratory Portfolio Web Application

A single unified Flask web application that houses **all** CSST 106 laboratory activities (Lab 1 through Lab 7). The user can upload images, configure algorithm parameters, execute computer vision techniques, and view high-resolution processed outputs directly in the browser.

---

## 📋 Laboratory Modules Directory

| Lab | Topic | Route | Key Techniques & Algorithms Implemented |
|:---:|:---|:---:|:---|
| **1** | **Image Manipulation** | `/lab1` | Matrix inspection, BGR color order, Grayscale conversion, Pixel manipulation, Center ROI cropping, Resizing, 90° Clockwise rotation. |
| **2** | **Edge Detection** | `/lab2` | Gaussian smoothing, Sobel X / Sobel Y gradient operators, Gradient magnitude combination, Canny optimal hysteresis edge detector. |
| **3** | **Histogram & Contrast** | `/lab3` | Global Grayscale Histogram Equalization, YUV Color Luminance Equalization, Linear Min-Max Stretching, CLAHE (Contrast Limited Adaptive Histogram Equalization), Pixel intensity histogram plotting. |
| **4** | **Feature Detection & Matching** | `/lab4` | SURF / SIFT / ORB keypoint detection with scale and orientation visualization, Brute-Force feature descriptor matching (Lowe's ratio test), detector speed/density benchmarking. |
| **5** | **PCA & Eigenfaces** | `/lab5` | High-dimensional image flattening, Principal Component Analysis (PCA) with whitening, Cumulative Explained Variance curve (90% threshold), Orthogonal Eigenface basis gallery, Multi-component facial reconstruction. |
| **6** | **YOLOv11 Object Detection** | `/lab6` | Real-time SOTA YOLOv11 deep learning inference, Bounding box prediction with class labels & confidences, Class breakdown summary. |
| **7** | **Image Segmentation** | `/lab7` | Global Otsu Thresholding, Adaptive Gaussian Thresholding, Watershed region segmentation with Euclidean distance transform markers, Canny closed contour segmentation, K-Means color clustering. |

---

## 🚀 Quick Start

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/kristel1016/CSST106-Computer-Vision-Labs.git
cd CSST106-Computer-Vision-Labs
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## 🌐 Live Hosting (Hugging Face Spaces)

This repository is pre-configured for **Hugging Face Spaces (Docker)** so anyone can use the web UI in a browser without downloading code:

1. Create a free Space on [Hugging Face Spaces](https://huggingface.co/spaces) and choose **Docker** as the Space SDK.
2. Connect or push this GitHub repository to the Space (the YAML header above and `Dockerfile` handle port `7860` and all dependencies automatically).
3. Share the Space's public URL (`https://huggingface.co/spaces/<username>/<space-name>`).
