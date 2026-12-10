# SAM 3 Few-Shot Segmentation & Adapter Training Platform

A containerized, end-to-end few-shot semantic segmentation pipeline built on top of Meta's frozen **Segment Anything Model 3 (`facebook/sam3`)** vision backbone. Designed for low-data regimes, it trains a lightweight convolutional segmentation adapter while keeping the foundation backbone frozen, reducing VRAM overhead and training time.

## Key Features
* **Frozen Backbone + Lightweight Adapter:** Extracts high-dimensional spatial embeddings from `facebook/sam3` and trains a custom 2D convolutional classification head (`1x1 Conv2d`) for multi-class segmentation.
* **Dual Execution Modes:**
  * **Interactive Web UI (Gradio):** Upload custom COCO-formatted `.zip` datasets, configure hyperparameters, monitor real-time Loss/mIoU curves, and run visual mask inference.
  * **Headless CLI (`train_cli.py`):** Optimized for High-Performance Computing (HPC) clusters (e.g., TRUBA) and automated batch runs.
* **Data Augmentation Pipeline:** Integrated `Albumentations` geometric and photometric transformations (flips, 90° rotations, brightness/contrast shifts) for small-sample generalization.
* **Reproducible Docker Environment:** GPU-accelerated PyTorch 2.6 + CUDA 12.4 container with persistent Hugging Face model caching (`hf_cache`).

---

## Interface Preview

| Model Training & Metrics | Multi-Class Segmentation Inference |
| :---: | :---: |
| ![Training UI](assets/training_ui.png) | ![Inference UI](assets/inference_ui.png) |

---

## Quick Start (Docker)

### 1. Prerequisites
* Docker & Docker Compose
* NVIDIA Container Toolkit (for GPU acceleration)
* A Hugging Face account with accepted access to `facebook/sam3`

### 2. Configure Environment
Clone the repository and create your `.env` file from the template:
```bash
git clone [https://github.com/kupeli1/sam3-fewshot-segmentation.git](https://github.com/kupeli1/sam3-fewshot-segmentation.git)
cd sam3-fewshot-segmentation
cp .env.example .env