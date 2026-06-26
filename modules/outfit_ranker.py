

import os
import numpy as np
from itertools import combinations
from tqdm import tqdm
import config
from modules.clip_extractor  import compute_similarity
from modules.color_analyzer  import score_outfit_colors
from modules.body_shape      import score_body_shape_compatibility



def load_all_features() -> dict:
    """
    Load all saved CLIP feature vectors from features folder.

    Returns:
        Dict mapping filename to 512-dim numpy array
        e.g. {'shirt_processed.npy': array([0.1, 0.3, ...])}
    """
    feature_files = [
        f for f in os.listdir(config.FEATURES_DIR)
        if f.endswith(".npy")
    ]

    if len(feature_files) == 0:
        print("No feature files found. Run clip_extractor first.")
        return {}

    features = {}
    for filename in feature_files:
        path = os.path.join(config.FEATURES_DIR, filename)
        features[filename] = np.load(path)

    print(f"Loaded features for {len(features)} clothing items")
    return features


def score_outfit_style(item_features: list) -> float:
    """
    Calculate style compatibility score for a group of items.

    Args:
        item_features: list of 512-dim numpy arrays

    Returns:
        Float 0.0-1.0 style compatibility score
    """
    if len(item_features) < 2:
        return 1.0

    # Calculate all pairwise cosine similarities
    scores = []
    for i in range(len(item_features)):
        for j in range(i + 1, len(item_features)):
            sim = compute_similarity(item_features[i], item_features[j])
            scores.append(sim)

    # Return average of all pairwise similarities
    return float(np.mean(scores))


def score_outfit_color_combination(image_paths: list) -> float:
    """
    Calculate color harmony score for a group of clothing items.

    Args:
        image_paths: list of full paths to processed images

    Returns:
        Float 0.0-1.0 color harmony score
    """
    if len(image_paths) < 2:
        return 1.0

    scores = []
    for i in range(len(image_paths)):
        for j in range(i + 1, len(image_paths)):
            score = score_outfit_colors(image_paths[i], image_paths[j])
            scores.append(score)

    return float(np.mean(scores))

def score_outfit_body_shape(filenames: list, body_shape: str) -> float:
    """
    Calculate body shape suitability score for outfit items.

    Args:
        filenames:  list of clothing item filenames
        body_shape: selected or detected body shape

    Returns:
        Float score (average suitability across all items)
    """
    scores = []
    for filename in filenames:
        score = score_body_shape_compatibility(filename, body_shape)
        scores.append(score)

    # Normalize to 0-1 range (multipliers can go above 1.0)
    avg_score = float(np.mean(scores))
    return min(avg_score, 1.0)


def rank_outfits(body_shape: str, top_k: int = 3) -> list:
    """
    Generate and rank all outfit combinations.

    Args:
        body_shape: selected or detected body shape name
        top_k:      number of top outfits to return

    Returns:
        List of dicts, each representing a ranked outfit:
        [
            {
                'rank':        1,
                'items':       ['shirt.png', 'trousers.png'],
                'image_paths': ['/full/path/shirt.png', ...],
                'style_score': 0.85,
                'color_score': 0.90,
                'body_score':  0.80,
                'final_score': 0.86,
            },
            ...
        ]
    """
    print("=" * 50)
    print("OUTFIT RANKER")
    print("=" * 50)

    # Step 1 — Load CLIP features
    features = load_all_features()
    if not features:
        return []

    # Get list of all clothing items
    # feature filename: "shirt_processed.npy"
    # image filename:   "shirt_processed.png"
    feature_filenames = list(features.keys())
    image_filenames   = [f.replace(".npy", ".png") for f in feature_filenames]

    print(f"Ranking outfits for body shape: {body_shape}")
    print(f"Total clothing items: {len(image_filenames)}")

    # Step 2 — Generate all combinations of 2 and 3 items
    all_combinations = []

    # Pairs (2 items)
    for combo in combinations(range(len(image_filenames)), 2):
        all_combinations.append(list(combo))

    # Triples (3 items) — only if we have 3+ items
    if len(image_filenames) >= 3:
        for combo in combinations(range(len(image_filenames)), 3):
            all_combinations.append(list(combo))

    print(f"Total combinations to evaluate: {len(all_combinations)}")

    # Step 3 — Score each combination
    ranked_outfits = []

    for combo_indices in tqdm(all_combinations, desc="Ranking outfits"):

        # Get filenames and paths for this combination
        combo_feature_files = [feature_filenames[i] for i in combo_indices]
        combo_image_files   = [image_filenames[i]   for i in combo_indices]
        combo_image_paths   = [
            os.path.join(config.PROCESSED_DIR, f)
            for f in combo_image_files
        ]

        # Skip if any image file doesn't exist
        if not all(os.path.exists(p) for p in combo_image_paths):
            continue

        # Get feature vectors for style scoring
        combo_features = [features[f] for f in combo_feature_files]

        # Calculate individual scores
        style_score = score_outfit_style(combo_features)
        color_score = score_outfit_color_combination(combo_image_paths)
        body_score  = score_outfit_body_shape(combo_image_files, body_shape)

        # Calculate final weighted score
        # Weights from config.py
        final_score = (
            style_score * config.WEIGHT_STYLE_SIMILARITY +
            color_score * config.WEIGHT_COLOR_HARMONY    +
            body_score  * config.WEIGHT_BODY_SHAPE
        )

        ranked_outfits.append({
            "items":       combo_image_files,
            "image_paths": combo_image_paths,
            "style_score": round(style_score, 4),
            "color_score": round(color_score, 4),
            "body_score":  round(body_score,  4),
            "final_score": round(final_score, 4),
        })

    # Step 4 — Sort by final score (highest first)
    ranked_outfits.sort(key=lambda x: x["final_score"], reverse=True)

    # Step 5 — Add rank numbers and return top_k
    top_outfits = []
    for i, outfit in enumerate(ranked_outfits[:top_k]):
        outfit["rank"] = i + 1
        top_outfits.append(outfit)

    # Print results
    print(f"\nTop {top_k} outfit combinations:")
    print("-" * 50)
    for outfit in top_outfits:
        print(f"\nRank #{outfit['rank']} — Score: {outfit['final_score']}")
        print(f"  Items:  {' + '.join(outfit['items'])}")
        print(f"  Style:  {outfit['style_score']}")
        print(f"  Color:  {outfit['color_score']}")
        print(f"  Body:   {outfit['body_score']}")

    return top_outfits


if __name__ == "__main__":

    body_shape = "pear"

    top_outfits = rank_outfits(body_shape=body_shape, top_k=3)

    print("\n" + "=" * 50)
    print("RANKING COMPLETE!")
    print(f"Found {len(top_outfits)} top outfit combinations")
    print("These will be passed to Stable Diffusion for generation")
    print("=" * 50)