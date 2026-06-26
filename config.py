# config.py
# -----------------------------------------------------------
# Central configuration for the wardrobe AI pipeline.
# All paths, model names, and tunable parameters live here.
# Other modules import from this file — never hardcode values
# inside the individual modules.
# -----------------------------------------------------------

import os

# -----------------------------------------------------------
# PATHS
# BASE_DIR automatically detects the wardrobe-ai folder
# regardless of where it is on any machine.
# -----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder where the user drops their clothing images
INPUT_DIR = os.path.join(BASE_DIR, "data", "input_clothes")

# Folder where background-removed images are saved
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Folder where final generated outfit images are saved
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output_outfits")

# Folder for storing extracted feature vectors (.npy files)
FEATURES_DIR = os.path.join(BASE_DIR, "data", "features")

# -----------------------------------------------------------
# MODEL SETTINGS
# CLIP_PRETRAINED points to the locally downloaded model file
# so it never needs internet connection to load.
# -----------------------------------------------------------
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = r"C:\Users\ARYA SREE ASHOK\.cache\huggingface\hub\ViT-B-32.pt"

SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"

# -----------------------------------------------------------
# COLOR ANALYSIS SETTINGS
# -----------------------------------------------------------
KMEANS_CLUSTERS = 3
MIN_SATURATION  = 30

# -----------------------------------------------------------
# OUTFIT RANKING WEIGHTS — must add up to 1.0
# -----------------------------------------------------------
WEIGHT_STYLE_SIMILARITY = 0.40
WEIGHT_COLOR_HARMONY    = 0.35
WEIGHT_BODY_SHAPE       = 0.25

# -----------------------------------------------------------
# STABLE DIFFUSION SETTINGS
# -----------------------------------------------------------

# More steps = better image quality but slower generation.
# Use 20 for testing, 30-50 for final results.
NUM_INFERENCE_STEPS = 25

# How strictly the image follows the text prompt.
# 7-8 is the sweet spot — too high causes over-saturation.
GUIDANCE_SCALE = 7.5

# Output image size in pixels (must be multiples of 8)
IMAGE_WIDTH  = 512
IMAGE_HEIGHT = 512

# -----------------------------------------------------------
# SUPPORTED IMAGE FILE TYPES
# -----------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}