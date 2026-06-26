#  Wardrobe AI — Intelligent Outfit Assistant

> An end-to-end AI-powered outfit recommendation and virtual try-on system built with Stable Diffusion v1.5, IDM-VTON, CLIP, and MediaPipe — running GPU-accelerated on CUDA.

---

##  Overview

Wardrobe AI is a modular, GPU-accelerated pipeline that combines computer vision, generative AI, and fashion intelligence to:

- Analyze your wardrobe using CLIP-based semantic embeddings
- Classify your body shape from a single photo using pose estimation
- Score and rank outfit combinations using a weighted multi-factor system
- Generate photorealistic virtual try-on images using Stable Diffusion v1.5 + IDM-VTON

No physical try-on needed. Upload your clothes, upload your photo, get your best outfits — rendered on you.

---

##  Features

| Feature | Description |
|---|---|
|  **Style Analysis** | CLIP extracts 512-dim feature vectors from each garment to capture style, texture, and aesthetic |
|  **Color Compatibility** | Dominant color extraction + color theory scoring across all outfit combinations |
|  **Body Shape Detection** | MediaPipe Pose estimates 33 keypoints → classifies into 5 body shapes |
|  **Smart Outfit Ranking** | Weighted scoring: Style 40% + Color 35% + Body Shape 25% → Top 3 outfits |
|  **Virtual Try-On** | IDM-VTON geometrically warps garments onto your body via Stable Diffusion |
|  **GPU Accelerated** | Full CUDA pipeline on RTX 5060 — real-time inference at scale |

---

## Architecture

```
User Photo + Wardrobe Images
            │
            ▼
   ┌─────────────────┐
   │  preprocessor   │  ← Resize, normalize, convert to tensors
   └────────┬────────┘
            │
     ┌──────┴───────┐
     │              │
     ▼              ▼
┌─────────┐   ┌──────────┐
│  CLIP   │   │MediaPipe │
│extractor│   │body_shape│
└────┬────┘   └────┬─────┘
     │              │
     ▼              ▼
┌──────────────────────┐
│    color_analyzer    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│    outfit_ranker     │  ← Weighted scoring → Top 3 outfits
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│      generator       │  ← Stable Diffusion v1.5 + IDM-VTON
└──────────┬───────────┘
           │
           ▼
  Top 3 Try-On Images
```

---

## Project Structure

```
wardrobe-ai/
│
├── modules/
│   ├── preprocessor.py       # Image cleaning, resizing, tensor conversion
│   ├── clip_extractor.py     # CLIP-based style feature extraction (512-dim vectors)
│   ├── color_analyzer.py     # Dominant color extraction + compatibility scoring
│   ├── body_shape.py         # MediaPipe pose estimation + body shape classification
│   ├── outfit_ranker.py      # Weighted multi-factor outfit scoring and ranking
│   └── generator.py          # Stable Diffusion v1.5 + IDM-VTON virtual try-on
│
├── config.py                 # Model paths, CUDA settings, scoring weights
├── main.py                   # FastAPI application entry point
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

### Generative AI
| Library | Version | Purpose |
|---|---|---|
| `diffusers` | 0.26.3 | Stable Diffusion v1.5 pipeline |
| `accelerate` | 0.27.2 | GPU-accelerated model inference |
| `transformers` | 4.37.0 | Hugging Face model loading |
| `open-clip-torch` | 2.24.0 | CLIP image + text feature extraction |

### Computer Vision
| Library | Version | Purpose |
|---|---|---|
| `torch` + `torchvision` | 2.1.0 / 0.16.0 | Deep learning backbone (CUDA) |
| `mediapipe` | 0.10.9 | Body pose estimation (33 keypoints) |
| `opencv-python` | 4.9.0.80 | Image processing and color analysis |
| `Pillow` | 10.2.0 | Image loading and manipulation |
| `rembg` | 2.0.50 | AI background removal |

### Backend & Utilities
| Library | Version | Purpose |
|---|---|---|
| `FastAPI` + `uvicorn` | — | REST API server |
| `numpy` | 1.26.4 | Numerical operations |
| `scikit-learn` | 1.4.0 | ML utilities and preprocessing |
| `matplotlib` | 3.8.3 | Visualization and plotting |

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support (recommended: 8GB+ VRAM)
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/wardrobe-ai.git
cd wardrobe-ai

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

---

##  Running the App

```bash
uvicorn main:app --reload
```

Then open your browser at:
```
http://localhost:8000
```

---

##  How the Ranking Works

Every possible top + bottom combination in your wardrobe is scored using:

```
Final Score = (Style Score × 0.40) + (Color Score × 0.35) + (Body Shape Score × 0.25)
```

| Factor | Weight | How It's Computed |
|---|---|---|
| Style Score | 40% | Cosine similarity between CLIP feature vectors of garments |
| Color Score | 35% | Color theory compatibility of dominant colors across items |
| Body Shape Score | 25% | How well the outfit flatters your detected body shape |

The top 3 scoring combinations are passed to the virtual try-on generator.

---

## Body Shape Classification

MediaPipe detects 33 pose keypoints from your photo. Shoulder, waist, and hip ratios are computed to classify your body shape:

| Shape | Shoulder/Hip Ratio | Characteristic |
|---|---|---|
| Inverted Triangle | > 1.2 | Broad shoulders, narrow hips |
| Rectangle | ≈ 1.0 | Shoulders and hips roughly equal |
| Hourglass | ≈ 1.0 + narrow waist | Balanced with defined waist |
| Pear | < 0.8 | Narrower shoulders, wider hips |
| Apple | Waist ≥ hips | Fuller midsection |

---

##  Hardware

Developed and tested on:
- **GPU:** NVIDIA RTX 5060 (CUDA)
- **Inference speed:** ~2–3 seconds per virtual try-on image
- **CLIP encoding:** ~50ms per garment image on GPU

---

##  Acknowledgements

- [IDM-VTON](https://github.com/yisol/IDM-VTON) — Identity-preserving virtual try-on
- [Stable Diffusion v1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5) — Base generative model
- [OpenAI CLIP](https://github.com/openai/CLIP) — Vision-language feature extraction
- [MediaPipe](https://github.com/google/mediapipe) — Pose estimation
- Developed in collaboration with [Claude AI](https://claude.ai) by Anthropic

---
