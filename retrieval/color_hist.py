"""
Color histogram baseline for image retrieval
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from tqdm import tqdm

from .preprocess import preprocess_for_color
from .utils import setup_logger

logger = setup_logger(__name__)


def extract_color_histogram(
    img: np.ndarray,
    color_space: str = 'hsv',
    bins: Tuple[int, int, int] = (32, 32, 8),
    normalize: bool = True
) -> np.ndarray:
    """
    Extract color histogram from an image
    
    Args:
        img: Input image (BGR format)
        color_space: Color space ('hsv', 'rgb', or 'lab')
        bins: Number of bins for each channel
        normalize: Whether to normalize the histogram
        
    Returns:
        Flattened color histogram
    """
    # Convert to specified color space
    if color_space == 'hsv':
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    elif color_space == 'rgb':
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif color_space == 'lab':
        img_converted = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    else:
        img_converted = img
    
    # Compute 3D histogram
    hist = cv2.calcHist(
        [img_converted],
        [0, 1, 2],
        None,
        bins,
        [0, 256, 0, 256, 0, 256]
    )
    
    # Flatten
    hist = hist.flatten().astype(np.float32)
    
    # Normalize
    if normalize:
        hist = hist / (hist.sum() + 1e-10)
    
    # L2 normalize for cosine similarity
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist / norm
    
    return hist


class ColorHistogramExtractor:
    """
    Color histogram feature extractor
    """
    
    def __init__(
        self,
        color_space: str = 'hsv',
        bins: Tuple[int, int, int] = (32, 32, 8),
        max_side: int = 512
    ):
        """
        Args:
            color_space: Color space to use ('hsv', 'rgb', or 'lab')
            bins: Number of bins for each channel
            max_side: Maximum image dimension
        """
        self.color_space = color_space
        self.bins = bins
        self.max_side = max_side
        self.feature_dim = np.prod(bins)
        
        logger.info(f"Color Histogram Extractor initialized:")
        logger.info(f"  Color space: {color_space}")
        logger.info(f"  Bins: {bins}")
        logger.info(f"  Feature dimension: {self.feature_dim}")
    
    def extract(self, image_path: Path) -> Optional[np.ndarray]:
        """
        Extract color histogram from an image
        
        Args:
            image_path: Path to image
            
        Returns:
            Color histogram or None if failed
        """
        # Preprocess image
        img = preprocess_for_color(image_path, max_side=self.max_side)
        if img is None:
            return None
        
        # Extract histogram
        hist = extract_color_histogram(
            img,
            color_space=self.color_space,
            bins=self.bins,
            normalize=True
        )
        
        return hist
    
    def extract_batch(self, image_paths: list) -> np.ndarray:
        """
        Extract color histograms from multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            Array of histograms (N x feature_dim)
        """
        histograms = []
        
        for img_path in tqdm(image_paths, desc="Extracting color histograms"):
            hist = self.extract(img_path)
            
            if hist is None:
                # Use zero vector for failed images
                hist = np.zeros(self.feature_dim, dtype=np.float32)
            
            histograms.append(hist)
        
        return np.vstack(histograms)


def compute_histogram_similarity(
    query_hist: np.ndarray,
    db_histograms: np.ndarray,
    metric: str = 'cosine'
) -> np.ndarray:
    """
    Compute similarity between query and database histograms
    
    Args:
        query_hist: Query histogram (D,)
        db_histograms: Database histograms (N x D)
        metric: Similarity metric ('cosine' or 'chi2')
        
    Returns:
        Similarity scores (N,)
    """
    if metric == 'cosine':
        # Cosine similarity (dot product for L2-normalized vectors)
        if query_hist.ndim == 1:
            query_hist = query_hist.reshape(1, -1)
        similarities = np.dot(db_histograms, query_hist.T).flatten()
    
    elif metric == 'chi2':
        # Chi-square distance (lower is better, so negate)
        # Chi2 = sum((a - b)^2 / (a + b))
        similarities = []
        for db_hist in db_histograms:
            eps = 1e-10
            chi2 = np.sum((query_hist - db_hist) ** 2 / (query_hist + db_hist + eps))
            # Convert distance to similarity (negate and add offset)
            similarity = -chi2
            similarities.append(similarity)
        similarities = np.array(similarities)
    
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return similarities
