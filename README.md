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

##  Quick Start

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
