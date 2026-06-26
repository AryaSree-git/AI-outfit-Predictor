

import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import config


def load_pipeline():
    """
    Load Stable Diffusion pipeline with IP-Adapter.

    Returns:
        pipe   : loaded pipeline with IP-Adapter
        device : 'cuda' or 'cpu'
    """
    from diffusers import StableDiffusionPipeline, DDIMScheduler

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Use float16 on GPU for faster generation and less VRAM
    # float32 on CPU as float16 is not supported
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("Loading Stable Diffusion pipeline...")

    # Load base Stable Diffusion 1.5
    pipe = StableDiffusionPipeline.from_pretrained(
        config.SD_MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False
    )

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    # Move to GPU/CPU
    pipe = pipe.to(device)


    print("Loading IP-Adapter...")
    pipe.load_ip_adapter(
        "models",
        subfolder="",
        weight_name="models/ip-adapter_sd15.bin",
        image_encoder_folder="models/image_encoder"
    )

    pipe.set_ip_adapter_scale(0.7)

    if device == "cuda":
    
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_attention_slicing()

    print("Pipeline with IP-Adapter loaded successfully!")
    return pipe, device

def prepare_clothing_image(image_path: str) -> Image.Image:
    """
    Load and prepare a clothing image for IP-Adapter.

    Args:
        image_path: path to processed clothing image

    Returns:
        PIL Image ready for IP-Adapter input
    """
    image = Image.open(image_path).convert("RGB")
    return image

def combine_clothing_images(image_paths: list) -> Image.Image:
    """
    Combine multiple clothing images into a single grid image
    for IP-Adapter reference input.

    Args:
        image_paths: list of paths to clothing images

    Returns:
        Combined PIL Image showing all clothing items
    """
    images = [prepare_clothing_image(p) for p in image_paths]

    if len(images) == 1:
        return images[0]

    size     = 256
    images   = [img.resize((size, size), Image.LANCZOS) for img in images]

    # Create a wide canvas to place images side by side
    total_width = size * len(images)
    canvas      = Image.new("RGB", (total_width, size), (255, 255, 255))

    for i, img in enumerate(images):
        canvas.paste(img, (i * size, 0))

    return canvas

def build_outfit_prompt(outfit_items: list, body_shape: str) -> str:
    """
    Build Stable Diffusion text prompt for an outfit.

    Args:
        outfit_items: list of clothing item filenames
        body_shape:   body shape for styling guidance

    Returns:
        Text prompt string
    """
    # Body shape styling hints for the prompt
    shape_hints = {
        "hourglass":         "fitted silhouette, defined waist, elegant pose",
        "pear":              "A-line silhouette, statement top, balanced pose",
        "apple":             "flowy top, empire waist, relaxed pose",
        "rectangle":         "layered look, belted outfit, confident pose",
        "inverted_triangle": "wide leg trousers, V-neck, grounded pose"
    }

    style_hint = shape_hints.get(body_shape, "stylish outfit, natural pose")

    prompt = (
        f"Full body fashion photo of a person, "
        f"{style_hint}, "
        f"wearing the exact outfit shown, "
        f"professional fashion photography, "
        f"studio lighting, clean white background, "
        f"sharp focus, high resolution, 8k, "
        f"fashion magazine style"
    )

    return prompt


def build_negative_prompt() -> str:
    return (
        "blurry, low quality, distorted, deformed, "
        "extra limbs, bad anatomy, missing limbs, "
        "watermark, text, logo, cropped, out of frame, "
        "duplicate, ugly, bad proportions, "
        "cartoon, anime, illustration, painting"
    )


def generate_outfit_image(
    pipe,
    prompt:               str,
    negative_prompt:      str,
    clothing_ref_image:   Image.Image,
    seed:                 int = 42
) -> Image.Image:
    """
    Generate outfit image using Stable Diffusion + IP-Adapter.

    Args:
        pipe:               loaded pipeline with IP-Adapter
        prompt:             text description
        negative_prompt:    things to avoid
        clothing_ref_image: combined clothing reference image
        seed:               random seed for reproducibility

    Returns:
        Generated PIL Image
    """
    generator = torch.Generator().manual_seed(seed)

    with torch.no_grad():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            # This is the key IP-Adapter input —
            # the actual clothing images as visual reference
            ip_adapter_image=clothing_ref_image,
            num_inference_steps=config.NUM_INFERENCE_STEPS,
            guidance_scale=config.GUIDANCE_SCALE,
            width=config.IMAGE_WIDTH,
            height=config.IMAGE_HEIGHT,
            generator=generator
        )

    return result.images[0]


def generate_all_outfits(
    top_outfits: list,
    body_shape:  str
) -> list:
    """
    Generate images for all top ranked outfit combinations.

    Args:
        top_outfits: list of outfit dicts from rank_outfits()
        body_shape:  body shape for prompt styling

    Returns:
        List of output image paths
    """
    if not top_outfits:
        print("No outfits to generate.")
        return []

    print("=" * 50)
    print("GENERATING OUTFIT IMAGES WITH IP-ADAPTER")
    print("=" * 50)

    
    pipe, device = load_pipeline()

    negative_prompt = build_negative_prompt()
    output_paths    = []

    for outfit in top_outfits:
        rank  = outfit["rank"]
        items = outfit["items"]
        paths = outfit["image_paths"]

        print(f"\nGenerating outfit #{rank}...")
        print(f"Items: {' + '.join(items)}")

        clothing_ref = combine_clothing_images(paths)

        # Build text prompt
        prompt = build_outfit_prompt(items, body_shape)
        print(f"Prompt: {prompt[:80]}...")

        image = generate_outfit_image(
            pipe=pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            clothing_ref_image=clothing_ref,
            seed=42 + rank
        )

        output_filename = f"outfit_rank{rank}_{body_shape}.png"
        output_path     = os.path.join(config.OUTPUT_DIR, output_filename)
        image.save(output_path)

        print(f"Saved: {output_path}")
        output_paths.append(output_path)

    print(f"\nAll outfits saved to: {config.OUTPUT_DIR}")
    return output_paths

if __name__ == "__main__":
    print("Testing IP-Adapter generator...")
    print("-" * 50)

    # Load pipeline
    pipe, device = load_pipeline()

    processed_files = [
        f for f in os.listdir(config.PROCESSED_DIR)
        if f.endswith(".png")
    ]

    if len(processed_files) == 0:
        print("No processed images found!")
        print("Run preprocessor first.")
        exit()
    test_items = processed_files[:2]
    test_paths = [
        os.path.join(config.PROCESSED_DIR, f)
        for f in test_items
    ]

    print(f"Using clothing items: {test_items}")

    clothing_ref = combine_clothing_images(test_paths)

    prompt          = build_outfit_prompt(test_items, "pear")
    negative_prompt = build_negative_prompt()

    print(f"Generating image...")
    print(f"Steps: {config.NUM_INFERENCE_STEPS}")

    image = generate_outfit_image(
        pipe=pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        clothing_ref_image=clothing_ref,
        seed=42
    )

    output_path = os.path.join(config.OUTPUT_DIR, "test_ip_adapter.png")
    image.save(output_path)

    print(f"\nImage saved to: {output_path}")
    print("Open data/output_outfits/test_ip_adapter.png to see result!")
    print("This image should show YOUR actual clothing items!")