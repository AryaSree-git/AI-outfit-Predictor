
import os
import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm
import config


def extract_dominant_colors(image_path: str) -> list:
    """
    Extract dominant colors from a clothing image using K-means.
    """
    image     = Image.open(image_path).convert("RGB")
    img_array = np.array(image)
    pixels    = img_array.reshape(-1, 3)

    # Filter out near-white and near-grey background pixels
    pixels_uint8 = pixels.astype(np.uint8)
    pixels_hsv   = cv2.cvtColor(
        pixels_uint8.reshape(1, -1, 3),
        cv2.COLOR_RGB2HSV
    ).reshape(-1, 3)

    saturated_mask   = pixels_hsv[:, 1] > config.MIN_SATURATION
    filtered_pixels  = pixels[saturated_mask]

    if len(filtered_pixels) < 100:
        filtered_pixels = pixels

    kmeans = KMeans(
        n_clusters=config.KMEANS_CLUSTERS,
        n_init=10,
        random_state=42
    )
    kmeans.fit(filtered_pixels)

    centers = kmeans.cluster_centers_.astype(int)
    labels  = kmeans.labels_
    counts  = np.bincount(labels)

    sorted_indices  = np.argsort(counts)[::-1]
    dominant_colors = [tuple(centers[i]) for i in sorted_indices]

    return dominant_colors


def rgb_to_hsl(rgb: tuple) -> tuple:
    """
    Convert RGB color tuple to HSL.
    H = 0-360 degrees (position on color wheel)
    S = 0-100 (how colorful)
    L = 0-100 (how light or dark)
    """
    r, g, b = rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0

    max_c = max(r, g, b)
    min_c = min(r, g, b)
    delta = max_c - min_c

    l = (max_c + min_c) / 2.0

    if delta == 0:
        s = 0.0
        h = 0.0
    else:
        s = delta / (1 - abs(2*l - 1))

        if max_c == r:
            h = 60 * (((g - b) / delta) % 6)
        elif max_c == g:
            h = 60 * (((b - r) / delta) + 2)
        else:
            h = 60 * (((r - g) / delta) + 4)

    return (h, s * 100, l * 100)


def score_color_harmony(color_a: tuple, color_b: tuple) -> float:
    """
    Score how well two RGB colors work together using color theory.

    Rules applied:
    - Neutral colors (low saturation) go with everything: 0.90
    - Complementary colors (180° apart on wheel):         0.95
    - Analogous colors (within 30° on wheel):             0.85
    - Monochromatic (same hue, different lightness):      0.88
    - Split complementary (around 150°):                  0.80
    - Triadic (around 120° apart):                        0.75
    - Clashing (30° to 90° apart):                        0.40
    """
    hsl_a        = rgb_to_hsl(color_a)
    hsl_b        = rgb_to_hsl(color_b)
    h_a, s_a, l_a = hsl_a
    h_b, s_b, l_b = hsl_b

    # Hue angle difference — max is 180°
    hue_diff = abs(h_a - h_b)
    if hue_diff > 180:
        hue_diff = 360 - hue_diff

    # Rule 1 — NEUTRAL goes with everything
    if s_a < 15 or s_b < 15:
        return 0.90

    # Rule 2 — COMPLEMENTARY
    if 150 <= hue_diff <= 180:
        return 0.95

    # Rule 3 — ANALOGOUS or MONOCHROMATIC
    if hue_diff <= 30:
        if hue_diff <= 10 and abs(l_a - l_b) > 20:
            return 0.88  # monochromatic
        return 0.85      # analogous

    # Rule 4 — SPLIT COMPLEMENTARY
    if 120 <= hue_diff < 150:
        return 0.80

    # Rule 5 — TRIADIC
    if 90 <= hue_diff < 120:
        return 0.75

    # Rule 6 — CLASHING
    return 0.40


def score_outfit_colors(image_path_a: str, image_path_b: str) -> float:
    """
    Score color compatibility between two clothing items.
    Compares all dominant colors with weighted scoring.
    Primary color weight = 0.6, secondary = 0.3, tertiary = 0.1
    """
    colors_a = extract_dominant_colors(image_path_a)
    colors_b = extract_dominant_colors(image_path_b)

    weights      = [0.6, 0.3, 0.1]
    total_score  = 0.0
    total_weight = 0.0

    for i, color_a in enumerate(colors_a):
        for j, color_b in enumerate(colors_b):
            weight        = weights[min(i, 2)] * weights[min(j, 2)]
            score         = score_color_harmony(color_a, color_b)
            total_score  += score * weight
            total_weight += weight

    return total_score / total_weight if total_weight > 0 else 0.5


def analyze_all_colors() -> dict:
    """
    Extract dominant colors for all processed clothing images.
    Returns dict mapping filename to list of dominant RGB colors.
    """
    all_files   = os.listdir(config.PROCESSED_DIR)
    image_files = [f for f in all_files if f.endswith(".png")]

    if len(image_files) == 0:
        print("No processed images found. Run preprocessor first.")
        return {}

    print(f"Analyzing colors for {len(image_files)} clothing items...")

    color_data = {}

    for filename in tqdm(image_files, desc="Analyzing colors"):
        image_path      = os.path.join(config.PROCESSED_DIR, filename)
        dominant_colors = extract_dominant_colors(image_path)
        color_data[filename] = dominant_colors

        print(f"\n{filename}:")
        for i, color in enumerate(dominant_colors):
            print(f"  Color {i+1}: RGB{color}")

    return color_data



if __name__ == "__main__":
    print("Starting color analysis...")
    print("-" * 50)

    # Step 1 — extract dominant colors for all items
    color_data = analyze_all_colors()

    # Step 2 — score harmony between first two items
    all_files = [
        f for f in os.listdir(config.PROCESSED_DIR)
        if f.endswith(".png")
    ]

    if len(all_files) >= 2:
        path_a = os.path.join(config.PROCESSED_DIR, all_files[0])
        path_b = os.path.join(config.PROCESSED_DIR, all_files[1])

        score = score_outfit_colors(path_a, path_b)

        print(f"\nColor harmony score between:")
        print(f"  Item 1: {all_files[0]}")
        print(f"  Item 2: {all_files[1]}")
        print(f"  Score:  {score:.4f}")
        print(f"  Meaning: 1.0=perfect match  0.0=clashing colors")

    print("\nColor analysis complete!")