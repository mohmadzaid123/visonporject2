"""
Create montage visualizations of retrieval results
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

from .preprocess import load_image
from .utils import setup_logger, ensure_dir

logger = setup_logger(__name__)


def create_retrieval_montage(
    query_path: Path,
    retrieved_paths: List[Path],
    retrieved_scores: List[float],
    save_path: Path,
    max_results: int = 10,
    thumbnail_size: Tuple[int, int] = (128, 128),
    add_labels: bool = True
) -> bool:
    """
    Create a montage image showing query and top retrieved results
    
    Args:
        query_path: Path to query image
        retrieved_paths: List of retrieved image paths
        retrieved_scores: Similarity scores
        save_path: Path to save montage
        max_results: Maximum number of results to show
        thumbnail_size: Size of each thumbnail (W, H)
        add_labels: Whether to add text labels
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Limit results
        retrieved_paths = retrieved_paths[:max_results]
        retrieved_scores = retrieved_scores[:max_results]
        
        # Load query image
        query_img = load_image(query_path, color_mode='bgr')
        if query_img is None:
            logger.error(f"Failed to load query image: {query_path}")
            return False
        
        # Resize query
        query_thumb = cv2.resize(query_img, thumbnail_size)
        
        # Load and resize retrieved images
        retrieved_thumbs = []
        for img_path in retrieved_paths:
            img = load_image(img_path, color_mode='bgr')
            if img is None:
                # Use black placeholder
                img = np.zeros((thumbnail_size[1], thumbnail_size[0], 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, thumbnail_size)
            retrieved_thumbs.append(img)
        
        # Calculate montage dimensions
        n_cols = min(5, max_results)
        n_rows = (len(retrieved_thumbs) + n_cols - 1) // n_cols
        
        # Add space for labels
        label_height = 30 if add_labels else 0
        thumb_h = thumbnail_size[1] + label_height
        thumb_w = thumbnail_size[0]
        
        # Create montage canvas
        # Layout: [Query] | [Top results in grid]
        montage_w = thumb_w + 20 + (n_cols * thumb_w)  # Query + gap + grid
        montage_h = max(thumb_h, n_rows * thumb_h)
        montage = np.ones((montage_h, montage_w, 3), dtype=np.uint8) * 255
        
        # Add query image with border
        border_color = (0, 255, 0)  # Green for query
        query_with_border = cv2.copyMakeBorder(
            query_thumb, 3, 3, 3, 3,
            cv2.BORDER_CONSTANT,
            value=border_color
        )
        y_offset = (montage_h - query_thumb.shape[0]) // 2
        montage[y_offset:y_offset+query_with_border.shape[0], 0:query_with_border.shape[1]] = query_with_border
        
        # Add "QUERY" label
        if add_labels:
            cv2.putText(
                montage, "QUERY",
                (10, y_offset + query_thumb.shape[0] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1
            )
        
        # Add retrieved images in grid
        x_start = thumb_w + 20
        
        for i, (thumb, score) in enumerate(zip(retrieved_thumbs, retrieved_scores)):
            row = i // n_cols
            col = i % n_cols
            
            x = x_start + col * thumb_w
            y = row * thumb_h
            
            # Add image
            montage[y:y+thumbnail_size[1], x:x+thumbnail_size[0]] = thumb
            
            # Add rank and score
            if add_labels:
                label = f"#{i+1} ({score:.3f})"
                cv2.putText(
                    montage, label,
                    (x + 5, y + thumbnail_size[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1
                )
        
        # Save montage
        ensure_dir(save_path.parent)
        cv2.imwrite(str(save_path), montage)
        logger.info(f"Montage saved to {save_path}")
        
        return True
    
    except Exception as e:
        logger.error(f"Error creating montage: {e}")
        return False


def create_simple_grid(
    image_paths: List[Path],
    save_path: Path,
    n_cols: int = 5,
    thumbnail_size: Tuple[int, int] = (128, 128)
) -> bool:
    """
    Create a simple grid of images
    
    Args:
        image_paths: List of image paths
        save_path: Path to save grid
        n_cols: Number of columns
        thumbnail_size: Size of each thumbnail
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Load and resize images
        thumbs = []
        for img_path in image_paths:
            img = load_image(img_path, color_mode='bgr')
            if img is None:
                img = np.zeros((thumbnail_size[1], thumbnail_size[0], 3), dtype=np.uint8)
            else:
                img = cv2.resize(img, thumbnail_size)
            thumbs.append(img)
        
        # Calculate grid dimensions
        n_rows = (len(thumbs) + n_cols - 1) // n_cols
        
        # Create grid canvas
        grid_h = n_rows * thumbnail_size[1]
        grid_w = n_cols * thumbnail_size[0]
        grid = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 255
        
        # Place images
        for i, thumb in enumerate(thumbs):
            row = i // n_cols
            col = i % n_cols
            
            y = row * thumbnail_size[1]
            x = col * thumbnail_size[0]
            
            grid[y:y+thumbnail_size[1], x:x+thumbnail_size[0]] = thumb
        
        # Save grid
        ensure_dir(save_path.parent)
        cv2.imwrite(str(save_path), grid)
        
        return True
    
    except Exception as e:
        logger.error(f"Error creating grid: {e}")
        return False
