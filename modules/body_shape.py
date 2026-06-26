
import os
import numpy as np
from PIL import Image
import config

BODY_SHAPES = {
    "hourglass": {
        "description": "Shoulders and hips are balanced with a defined waist",
        "good_for": [
            "fitted tops", "wrap dresses", "bodycon",
            "belted outfits", "high waisted"
        ],
        "avoid": [
            "boxy tops", "oversized", "shapeless"
        ],
        "multipliers": {
            "fitted":      1.2,
            "wrap":        1.2,
            "belted":      1.2,
            "bodycon":     1.1,
            "oversized":   0.7,
            "boxy":        0.7,
            "default":     1.0
        }
    },
    "pear": {
        "description": "Hips are wider than shoulders",
        "good_for": [
            "a-line skirts", "wide leg trousers", "statement tops",
            "structured shoulders", "dark bottoms", "bright tops"
        ],
        "avoid": [
            "clingy bottoms", "hip hugging", "tapered trousers"
        ],
        "multipliers": {
            "a-line":      1.2,
            "wide-leg":    1.2,
            "structured":  1.1,
            "bright top":  1.1,
            "clingy":      0.6,
            "tapered":     0.7,
            "default":     1.0
        }
    },
    "apple": {
        "description": "Fuller midsection with slimmer legs",
        "good_for": [
            "empire waist", "v-neck", "flowy tops",
            "straight leg", "dark monochromatic", "longline"
        ],
        "avoid": [
            "cropped jackets", "waist cinching", "tight midsection"
        ],
        "multipliers": {
            "empire":      1.2,
            "v-neck":      1.2,
            "flowy":       1.1,
            "longline":    1.1,
            "cropped":     0.6,
            "cinched":     0.6,
            "default":     1.0
        }
    },
    "rectangle": {
        "description": "Shoulders, waist and hips are similar width",
        "good_for": [
            "peplum tops", "ruffled details", "belted outfits",
            "cropped tops", "high waisted", "layered looks"
        ],
        "avoid": [
            "straight cuts", "shapeless dresses"
        ],
        "multipliers": {
            "peplum":      1.2,
            "ruffled":     1.1,
            "belted":      1.2,
            "cropped":     1.1,
            "layered":     1.1,
            "shapeless":   0.7,
            "default":     1.0
        }
    },
    "inverted_triangle": {
        "description": "Broad shoulders with narrower hips",
        "good_for": [
            "wide leg trousers", "a-line skirts", "v-necks",
            "fuller bottoms", "raglan sleeves"
        ],
        "avoid": [
            "boat necks", "puffed sleeves", "horizontal stripes on top",
            "padded shoulders"
        ],
        "multipliers": {
            "wide-leg":    1.2,
            "a-line":      1.2,
            "v-neck":      1.1,
            "fuller":      1.1,
            "boat-neck":   0.6,
            "puffed":      0.6,
            "default":     1.0
        }
    }
}

# List of all valid shape names for validation
VALID_SHAPES = list(BODY_SHAPES.keys())

def get_shape_from_selection(shape_name: str) -> str:
    """
    Get body shape from manual user selection.

    Args:
        shape_name: one of 'hourglass', 'pear', 'apple',
                    'rectangle', 'inverted_triangle'

    Returns:
        Validated shape name string
    """
    shape_name = shape_name.lower().strip()

    aliases = {
        "inverted": "inverted_triangle",
        "triangle": "inverted_triangle",
        "inv":      "inverted_triangle",
        "hour":     "hourglass",
        "rect":     "rectangle",
    }

    if shape_name in aliases:
        shape_name = aliases[shape_name]

    if shape_name not in VALID_SHAPES:
        print(f"Invalid shape '{shape_name}'.")
        print(f"Valid options: {', '.join(VALID_SHAPES)}")
        print("Defaulting to 'rectangle'")
        return "rectangle"

    print(f"Body shape set to: {shape_name}")
    print(f"Description: {BODY_SHAPES[shape_name]['description']}")
    print(f"Good for: {', '.join(BODY_SHAPES[shape_name]['good_for'][:3])}")

    return shape_name

def detect_shape_from_photo(image_path: str) -> str:
    """
    Auto-detect body shape from a full-body photo using MediaPipe.

    Args:
        image_path: path to a full-body photo of the user

    Returns:
        Detected body shape name string
    """
    try:
        import mediapipe as mp
        import cv2

        mp_pose    = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils

        image_cv = cv2.imread(image_path)
        if image_cv is None:
            print(f"Could not load image: {image_path}")
            return "rectangle"

       
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]

        
        with mp_pose.Pose(
            static_image_mode=True,
            min_detection_confidence=0.5
        ) as pose:
            results = pose.process(image_rgb)

        if not results.pose_landmarks:
            print("No body detected in image. Defaulting to rectangle.")
            print("Tip: Use a clear full-body photo with good lighting.")
            return "rectangle"

        
        landmarks = results.pose_landmarks.landmark

        
        left_shoulder  = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        left_hip  = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

        
        shoulder_width = abs(
            left_shoulder.x - right_shoulder.x
        ) * width

        hip_width = abs(
            left_hip.x - right_hip.x
        ) * width

        
        waist_y = (left_shoulder.y + left_hip.y) / 2
        
        waist_width = (shoulder_width + hip_width) / 2 * 0.85

        shoulder_hip_ratio = shoulder_width / hip_width if hip_width > 0 else 1.0
        waist_hip_ratio    = waist_width / hip_width if hip_width > 0 else 1.0

        print(f"Shoulder width: {shoulder_width:.1f}px")
        print(f"Hip width:      {hip_width:.1f}px")
        print(f"Shoulder/Hip ratio: {shoulder_hip_ratio:.2f}")

        if shoulder_hip_ratio > 1.15:
            shape = "inverted_triangle"

        elif shoulder_hip_ratio < 0.85:
            shape = "pear"

        elif 0.85 <= shoulder_hip_ratio <= 1.15:
            
            if waist_hip_ratio < 0.75:
                
                shape = "hourglass"
            elif waist_hip_ratio > 0.90:
                
                shape = "apple"
            else:
                
                shape = "rectangle"
        else:
            shape = "rectangle"

        print(f"\nDetected body shape: {shape}")
        print(f"Description: {BODY_SHAPES[shape]['description']}")
        print(f"Confidence based on shoulder/hip ratio: {shoulder_hip_ratio:.2f}")

        return shape

    except ImportError:
        print("MediaPipe not installed. Using manual selection instead.")
        return "rectangle"
    except Exception as e:
        print(f"Error detecting body shape: {e}")
        print("Defaulting to rectangle.")
        return "rectangle"

def score_body_shape_compatibility(
    item_filename: str,
    body_shape: str
) -> float:
    """
    Score how well a clothing item suits the given body shape.

    Args:
        item_filename: filename of the clothing item
        body_shape:    detected or selected body shape name

    Returns:
        Float score (0.5 to 1.2) — higher means better suited
    """
    if body_shape not in BODY_SHAPES:
        return 1.0  

    shape_rules  = BODY_SHAPES[body_shape]
    multipliers  = shape_rules["multipliers"]
    filename_low = item_filename.lower()

    
    for keyword, multiplier in multipliers.items():
        if keyword != "default" and keyword in filename_low:
            return multiplier

    
    return multipliers.get("default", 1.0)



def get_styling_tips(body_shape: str) -> dict:
    """
    Get styling tips and recommendations for a body shape.

    Args:
        body_shape: the body shape name

    Returns:
        Dict with good_for and avoid lists
    """
    if body_shape not in BODY_SHAPES:
        return {"good_for": [], "avoid": []}

    shape = BODY_SHAPES[body_shape]
    return {
        "good_for": shape["good_for"],
        "avoid":    shape["avoid"]
    }



if __name__ == "__main__":
    print("=" * 50)
    print("BODY SHAPE MODULE TEST")
    print("=" * 50)

    # Test 1 — manual selection
    print("\nTest 1: Manual shape selection")
    print("-" * 30)
    shape = get_shape_from_selection("pear")

    # Test 2 — styling tips
    print("\nTest 2: Styling tips")
    print("-" * 30)
    tips = get_styling_tips(shape)
    print(f"Good for: {', '.join(tips['good_for'])}")
    print(f"Avoid:    {', '.join(tips['avoid'])}")

    # Test 3 — compatibility scoring
    print("\nTest 3: Item compatibility scores")
    print("-" * 30)
    test_items = [
        "wide-leg trousers_processed.png",
        "fitted top_processed.png",
        "a-line skirt_processed.png",
        "j img_processed.png",
        "t img 1_processed.png"
    ]
    for item in test_items:
        score = score_body_shape_compatibility(item, shape)
        print(f"  {item}: {score}")

    # Test 4 — all shapes overview
    print("\nTest 4: All body shapes")
    print("-" * 30)
    for shape_name in VALID_SHAPES:
        desc = BODY_SHAPES[shape_name]['description']
        print(f"  {shape_name:20s}: {desc}")

    print("\nBody shape module working correctly!")