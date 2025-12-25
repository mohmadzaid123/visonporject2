"""
SIFT and RootSIFT feature extraction
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import sys

from .preprocess import preprocess_for_sift
from .utils import setup_logger

logger = setup_logger(__name__)


def check_sift_available() -> bool:
    """
    Check if SIFT is available in OpenCV
    
    Returns:
        True if SIFT is available, False otherwise
    """
    try:
        sift = cv2.SIFT_create()
        return True
    except AttributeError:
        return False


def create_sift_detector(
    nfeatures: int = 500,
    nOctaveLayers: int = 3,
    contrastThreshold: float = 0.04,
    edgeThreshold: int = 10,
    sigma: float = 1.6
) -> cv2.SIFT:
    """
    Create a SIFT detector with specified parameters
    
    Args:
        nfeatures: Number of best features to retain
        nOctaveLayers: Number of layers in each octave
        contrastThreshold: Contrast threshold for filtering weak features
        edgeThreshold: Edge threshold for filtering edge-like features
        sigma: Gaussian sigma for first octave
        
    Returns:
        SIFT detector object
    """
    if not check_sift_available():
        logger.error("SIFT is not available in your OpenCV installation!")
        logger.error("Please install opencv-contrib-python:")
        logger.error("  pip uninstall opencv-python opencv-contrib-python -y")
        logger.error("  pip install opencv-contrib-python")
        sys.exit(1)
    
    return cv2.SIFT_create(
        nfeatures=nfeatures,
        nOctaveLayers=nOctaveLayers,
        contrastThreshold=contrastThreshold,
        edgeThreshold=edgeThreshold,
        sigma=sigma
    )


def extract_sift(
    img: np.ndarray,
    detector: cv2.SIFT
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extract SIFT keypoints and descriptors from an image
    
    Args:
        img: Grayscale image
        detector: SIFT detector object
        
    Returns:
        Tuple of (keypoints as Nx2 array, descriptors as Nx128 array)
        Returns (None, None) if no keypoints found
    """
    try:
        keypoints, descriptors = detector.detectAndCompute(img, None)
        
        if keypoints is None or descriptors is None or len(keypoints) == 0:
            return None, None
        
        # Convert keypoints to numpy array (x, y coordinates)
        kp_coords = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        
        # Descriptors are already float32 Nx128
        return kp_coords, descriptors
    
    except Exception as e:
        logger.error(f"Error extracting SIFT: {e}")
        return None, None


def rootsift_transform(descriptors: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Apply RootSIFT transformation to SIFT descriptors
    
    RootSIFT improves performance by:
    1. L1 normalize each descriptor
    2. Take element-wise square root
    3. (Optional) L2 normalize - we do this for better similarity measurement
    
    Args:
        descriptors: SIFT descriptors (Nx128)
        eps: Small epsilon for numerical stability
        
    Returns:
        RootSIFT descriptors (Nx128)
    """
    if descriptors is None or len(descriptors) == 0:
        return descriptors
    
    # L1 normalization
    descriptors = descriptors.astype(np.float32)
    l1_norm = np.sum(descriptors, axis=1, keepdims=True)
    l1_norm = np.maximum(l1_norm, eps)  # Avoid division by zero
    descriptors = descriptors / l1_norm
    
    # Element-wise square root
    descriptors = np.sqrt(descriptors)
    
    # L2 normalization (recommended for better cosine similarity)
    l2_norm = np.linalg.norm(descriptors, axis=1, keepdims=True)
    l2_norm = np.maximum(l2_norm, eps)
    descriptors = descriptors / l2_norm
    
    return descriptors


def extract_features(
    image_path: Path,
    detector: cv2.SIFT,
    max_side: int = 512,
    use_rootsift: bool = True
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Tuple[int, int]]:
    """
    Complete feature extraction pipeline
    
    Args:
        image_path: Path to image
        detector: SIFT detector
        max_side: Maximum image dimension
        use_rootsift: Whether to apply RootSIFT transformation
        
    Returns:
        Tuple of (keypoint coordinates, descriptors, image shape (H, W))
    """
    # Preprocess image
    img = preprocess_for_sift(image_path, max_side=max_side)
    if img is None:
        return None, None, (0, 0)
    
    img_shape = img.shape[:2]  # (H, W)
    
    # Extract SIFT
    keypoints, descriptors = extract_sift(img, detector)
    if descriptors is None:
        return None, None, img_shape
    
    # Apply RootSIFT if requested
    if use_rootsift:
        descriptors = rootsift_transform(descriptors)
    
    return keypoints, descriptors, img_shape


class SIFTExtractor:
    """
    Wrapper class for SIFT/RootSIFT extraction
    """
    
    def __init__(
        self,
        nfeatures: int = 500,
        contrastThreshold: float = 0.04,
        edgeThreshold: int = 10,
        use_rootsift: bool = True,
        max_side: int = 512
    ):
        """
        Args:
            nfeatures: Number of features to retain
            contrastThreshold: Contrast threshold
            edgeThreshold: Edge threshold
            use_rootsift: Whether to use RootSIFT
            max_side: Maximum image dimension
        """
        self.nfeatures = nfeatures
        self.contrastThreshold = contrastThreshold
        self.edgeThreshold = edgeThreshold
        self.use_rootsift = use_rootsift
        self.max_side = max_side
        
        self.detector = create_sift_detector(
            nfeatures=nfeatures,
            contrastThreshold=contrastThreshold,
            edgeThreshold=edgeThreshold
        )
        
        logger.info(f"SIFT Extractor initialized:")
        logger.info(f"  nfeatures={nfeatures}")
        logger.info(f"  use_rootsift={use_rootsift}")
        logger.info(f"  max_side={max_side}")
    
    def extract(self, image_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Tuple[int, int]]:
        """Extract features from an image"""
        return extract_features(
            image_path,
            self.detector,
            max_side=self.max_side,
            use_rootsift=self.use_rootsift
        )
