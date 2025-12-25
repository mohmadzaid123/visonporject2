"""
Image preprocessing utilities
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from .utils import setup_logger

logger = setup_logger(__name__)


def load_image(image_path: Path, color_mode: str = 'bgr') -> Optional[np.ndarray]:
    """
    Load an image from disk
    
    Args:
        image_path: Path to image
        color_mode: 'bgr', 'rgb', or 'gray'
        
    Returns:
        Image as numpy array or None if failed
    """
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            logger.error(f"Failed to load image: {image_path}")
            return None
        
        if color_mode == 'rgb':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif color_mode == 'gray':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        return img
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def resize_image(
    img: np.ndarray, 
    max_side: int = 512,
    keep_aspect: bool = True
) -> Tuple[np.ndarray, float]:
    """
    Resize image while optionally preserving aspect ratio
    
    Args:
        img: Input image
        max_side: Maximum dimension
        keep_aspect: Whether to keep aspect ratio
        
    Returns:
        Resized image and scale factor
    """
    h, w = img.shape[:2]
    
    if max(h, w) <= max_side:
        return img, 1.0
    
    if keep_aspect:
        # Scale so that the larger dimension becomes max_side
        scale = max_side / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
    else:
        new_w = max_side
        new_h = max_side
        scale = max_side / max(h, w)
    
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_resized, scale


def preprocess_image(
    image_path: Path,
    max_side: int = 512,
    to_gray: bool = True,
    normalize: bool = False
) -> Optional[np.ndarray]:
    """
    Complete preprocessing pipeline for an image
    
    Args:
        image_path: Path to image
        max_side: Maximum dimension
        to_gray: Convert to grayscale
        normalize: Normalize pixel values to [0, 1]
        
    Returns:
        Preprocessed image or None if failed
    """
    # Load image
    img = load_image(image_path, color_mode='bgr')
    if img is None:
        return None
    
    # Resize
    img, _ = resize_image(img, max_side=max_side, keep_aspect=True)
    
    # Convert to grayscale if needed
    if to_gray and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Normalize
    if normalize:
        img = img.astype(np.float32) / 255.0
    
    return img


def preprocess_for_sift(image_path: Path, max_side: int = 512) -> Optional[np.ndarray]:
    """
    Preprocess image specifically for SIFT feature extraction
    
    Args:
        image_path: Path to image
        max_side: Maximum dimension
        
    Returns:
        Grayscale preprocessed image or None if failed
    """
    return preprocess_image(image_path, max_side=max_side, to_gray=True, normalize=False)


def preprocess_for_color(image_path: Path, max_side: int = 512) -> Optional[np.ndarray]:
    """
    Preprocess image for color histogram features
    
    Args:
        image_path: Path to image
        max_side: Maximum dimension
        
    Returns:
        Color preprocessed image (BGR) or None if failed
    """
    img = load_image(image_path, color_mode='bgr')
    if img is None:
        return None
    
    img, _ = resize_image(img, max_side=max_side, keep_aspect=True)
    return img
