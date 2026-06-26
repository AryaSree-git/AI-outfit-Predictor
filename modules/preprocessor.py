

import os                          # for file and folder operations
from PIL import Image              # Pillow — opens and saves images
from rembg import remove           # removes background using U2-Net model
from tqdm import tqdm              # shows a progress bar in terminal
import config                      # our central settings file


def remove_background(image: Image.Image) -> Image.Image:
  
    output = remove(image)
    return output


def resize_image(image: Image.Image) -> Image.Image:
    """
    Resize image to standard dimensions defined in config.py.
    
    Args:
        image: A Pillow Image object
    
    Returns:
        Resized Pillow Image object
    """
    size = (config.IMAGE_WIDTH, config.IMAGE_HEIGHT)
    return image.resize(size, Image.LANCZOS)



def paste_on_white(image: Image.Image) -> Image.Image:
    """
    Paste a transparent background image onto white background.
    Converts RGBA → RGB which all models expect.
    
    Args:
        image: RGBA Pillow Image (after background removal)
    
    Returns:
        RGB Pillow Image on white background
    """
    # Create a new white RGB image of the same size
    white_bg = Image.new("RGB", image.size, (255, 255, 255))
    
    # If the image has an alpha (transparency) channel, use it
    # as a mask so only the clothing pixels are pasted over white
    if image.mode == "RGBA":
        white_bg.paste(image, mask=image.split()[3])  # [3] = alpha channel
    else:
        white_bg.paste(image)
    
    return white_bg


def preprocess_all():
    """
    Process all clothing images in data/input_clothes/ folder.
    Saves cleaned images to data/processed/ folder.
    """
    
    # Get list of all files in input folder
    all_files = os.listdir(config.INPUT_DIR)
    
    # Filter to only image files using our supported extensions from config
    image_files = [
        f for f in all_files
        if os.path.splitext(f)[1].lower() in config.SUPPORTED_EXTENSIONS
    ]
    
    # If no images found, tell the user and stop
    if len(image_files) == 0:
        print("No images found in:", config.INPUT_DIR)
        print("Please add some clothing images and try again.")
        return
    
    print(f"Found {len(image_files)} clothing images. Starting preprocessing...")
    
    # tqdm wraps the list and shows a live progress bar:
    # Processing images: 100%|████████| 5/5 [00:12<00:00]
    for filename in tqdm(image_files, desc="Processing images"):
        
        # Build full path to the input image
        input_path = os.path.join(config.INPUT_DIR, filename)
        
        # Build full path where we'll save the processed image
        # We always save as .png to preserve quality (no JPEG compression)
        base_name = os.path.splitext(filename)[0]  # removes extension
        output_filename = base_name + "_processed.png"
        output_path = os.path.join(config.PROCESSED_DIR, output_filename)
        
        # Skip if already processed (useful when adding new items later)
        if os.path.exists(output_path):
            continue
        
        try:
           
            image = Image.open(input_path).convert("RGB")
            
            image = remove_background(image)
            
            image = paste_on_white(image)
            
            image = resize_image(image)
        
            image.save(output_path)
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    print(f"Done! Processed images saved to: {config.PROCESSED_DIR}")


if __name__ == "__main__":
    preprocess_all()