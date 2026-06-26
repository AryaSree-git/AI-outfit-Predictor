import os
import numpy as np           
import torch                 
import open_clip             
from PIL import Image        
from tqdm import tqdm        
import config                

def load_clip_model():
    """
    Load the CLIP model and preprocessing function.
    
    Returns:
        model       : the CLIP neural network
        preprocess  : function that prepares images for CLIP
        device      : 'cuda' if GPU available, else 'cpu'
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL_NAME,
        pretrained=config.CLIP_PRETRAINED
    )
    
    model = model.to(device)
    

    model.eval()
    
    return model, preprocess, device

def extract_features(image_path: str, model, preprocess, device) -> np.ndarray:
    """
    Extract CLIP feature vector from a single clothing image.
    
    Args:
        image_path : full path to the processed clothing image
        model      : loaded CLIP model
        preprocess : CLIP's image preprocessing function
        device     : 'cuda' or 'cpu'
    
    Returns:
        512-dimensional numpy array (the feature vector)
    """
  
    image = Image.open(image_path).convert("RGB")
    
    
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
       
        features = model.encode_image(image_tensor)
       
        features = features / features.norm(dim=-1, keepdim=True)
    
    
    return features.cpu().numpy()[0]

def extract_all_features():
    """
    Extract and save CLIP features for all processed clothing images.
    Saves one .npy file per image in data/features/ folder.
    """
    print("Loading CLIP model...")
    model, preprocess, device = load_clip_model()
    print("CLIP model loaded successfully!")
    
    all_files = os.listdir(config.PROCESSED_DIR)
    image_files = [f for f in all_files if f.endswith(".png")]
    
    if len(image_files) == 0:
        print("No processed images found in:", config.PROCESSED_DIR)
        print("Please run preprocessor.py first.")
        return
    
    print(f"Extracting features from {len(image_files)} images...")
    
    all_features = {}
    
    for filename in tqdm(image_files, desc="Extracting features"):
        
        image_path = os.path.join(config.PROCESSED_DIR, filename)
        
        feature_filename = filename.replace(".png", ".npy")
        feature_path = os.path.join(config.FEATURES_DIR, feature_filename)
        
        if os.path.exists(feature_path):
            all_features[filename] = np.load(feature_path)
            continue
        
        features = extract_features(image_path, model, preprocess, device)
        
        np.save(feature_path, features)
        
        all_features[filename] = features
    
    print(f"Done! Features saved to: {config.FEATURES_DIR}")
    print(f"Each clothing item is now represented as a 512-dimensional vector")
    
    return all_features



def compute_similarity(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two CLIP feature vectors.
    
    Args:
        features_a : 512-dim numpy array for item A
        features_b : 512-dim numpy array for item B
    
    Returns:
        Float between -1 and 1 (higher = more similar)
    """
    
    return float(np.dot(features_a, features_b))

if __name__ == "__main__":
    features = extract_all_features()
    
    if features and len(features) >= 2:
        items = list(features.keys())
        sim = compute_similarity(features[items[0]], features[items[1]])
        print(f"\nSimilarity between '{items[0]}' and '{items[1]}': {sim:.4f}")
        print("(1.0 = identical, 0.0 = completely different)")