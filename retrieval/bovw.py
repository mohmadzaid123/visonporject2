"""
Bag of Visual Words (BoVW) implementation
Includes vocabulary learning and quantization
"""
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from sklearn.cluster import MiniBatchKMeans, KMeans
from tqdm import tqdm
import random

from .utils import setup_logger, save_pickle, load_pickle, file_exists

logger = setup_logger(__name__)


class BoVWVocabulary:
    """
    Bag of Visual Words vocabulary
    Handles k-means clustering for visual word creation
    """
    
    def __init__(
        self,
        n_clusters: int = 1000,
        batch_size: int = 1000,
        use_minibatch: bool = True,
        random_state: int = 42
    ):
        """
        Args:
            n_clusters: Number of visual words (vocabulary size K)
            batch_size: Batch size for MiniBatchKMeans
            use_minibatch: Use MiniBatchKMeans (faster) or standard KMeans
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.use_minibatch = use_minibatch
        self.random_state = random_state
        
        if use_minibatch:
            self.kmeans = MiniBatchKMeans(
                n_clusters=n_clusters,
                batch_size=batch_size,
                random_state=random_state,
                verbose=0,
                max_iter=100,
                n_init=3
            )
        else:
            self.kmeans = KMeans(
                n_clusters=n_clusters,
                random_state=random_state,
                verbose=0,
                max_iter=100,
                n_init=3
            )
        
        self.cluster_centers_ = None
        self.is_fitted = False
    
    def fit(self, descriptors: np.ndarray) -> 'BoVWVocabulary':
        """
        Train vocabulary on descriptors
        
        Args:
            descriptors: Concatenated descriptors (N x 128)
            
        Returns:
            Self
        """
        logger.info(f"Training vocabulary with {len(descriptors)} descriptors...")
        logger.info(f"K={self.n_clusters}, Method={'MiniBatchKMeans' if self.use_minibatch else 'KMeans'}")
        
        self.kmeans.fit(descriptors)
        self.cluster_centers_ = self.kmeans.cluster_centers_
        self.is_fitted = True
        
        logger.info(f"Vocabulary training complete. Centers shape: {self.cluster_centers_.shape}")
        return self
    
    def predict(self, descriptors: np.ndarray) -> np.ndarray:
        """
        Assign descriptors to visual words
        
        Args:
            descriptors: Descriptors to quantize (N x 128)
            
        Returns:
            Visual word indices (N,)
        """
        if not self.is_fitted:
            raise ValueError("Vocabulary not fitted yet!")
        
        # Use manual distance calculation instead of predict() to avoid scikit-learn version issues
        distances = np.linalg.norm(descriptors[:, np.newaxis] - self.cluster_centers_, axis=2)
        return np.argmin(distances, axis=1)
    
    def save(self, filepath: Path) -> None:
        """Save vocabulary to disk"""
        data = {
            'n_clusters': self.n_clusters,
            'cluster_centers': self.cluster_centers_,
            'is_fitted': self.is_fitted
        }
        save_pickle(data, filepath)
        logger.info(f"Vocabulary saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Path) -> 'BoVWVocabulary':
        """Load vocabulary from disk"""
        data = load_pickle(filepath)
        
        vocab = cls(n_clusters=data['n_clusters'])
        vocab.cluster_centers_ = data['cluster_centers']
        vocab.is_fitted = data['is_fitted']
        vocab.kmeans.cluster_centers_ = data['cluster_centers']
        
        logger.info(f"Vocabulary loaded from {filepath}")
        return vocab


def gather_descriptors_for_vocab(
    descriptor_list: List[Tuple[np.ndarray, str]],
    max_descriptors_total: int = 200000,
    max_per_image: Optional[int] = None
) -> np.ndarray:
    """
    Gather and subsample descriptors for vocabulary training
    
    Args:
        descriptor_list: List of (descriptors, image_path) tuples
        max_descriptors_total: Maximum total descriptors to use
        max_per_image: Maximum descriptors per image
        
    Returns:
        Concatenated descriptors array
    """
    all_descriptors = []
    
    for descriptors, _ in descriptor_list:
        if descriptors is None or len(descriptors) == 0:
            continue
        
        # Subsample per image if needed
        if max_per_image and len(descriptors) > max_per_image:
            indices = np.random.choice(len(descriptors), max_per_image, replace=False)
            descriptors = descriptors[indices]
        
        all_descriptors.append(descriptors)
    
    # Concatenate all descriptors
    all_descriptors = np.vstack(all_descriptors)
    logger.info(f"Gathered {len(all_descriptors)} descriptors from {len(descriptor_list)} images")
    
    # Subsample if too many
    if len(all_descriptors) > max_descriptors_total:
        logger.info(f"Subsampling to {max_descriptors_total} descriptors...")
        indices = np.random.choice(len(all_descriptors), max_descriptors_total, replace=False)
        all_descriptors = all_descriptors[indices]
    
    return all_descriptors


def quantize_descriptors(
    descriptors: np.ndarray,
    vocabulary: BoVWVocabulary
) -> np.ndarray:
    """
    Quantize descriptors to visual words
    
    Args:
        descriptors: Image descriptors (N x 128)
        vocabulary: Trained vocabulary
        
    Returns:
        Visual word indices (N,)
    """
    if descriptors is None or len(descriptors) == 0:
        return np.array([], dtype=np.int32)
    
    return vocabulary.predict(descriptors)


def build_histogram(
    visual_words: np.ndarray,
    n_clusters: int,
    normalize: bool = True,
    norm_type: str = 'l2'
) -> np.ndarray:
    """
    Build histogram from visual word assignments
    
    Args:
        visual_words: Visual word indices (N,)
        n_clusters: Vocabulary size K
        normalize: Whether to normalize
        norm_type: 'l1' or 'l2' normalization
        
    Returns:
        Histogram of length K
    """
    if len(visual_words) == 0:
        return np.zeros(n_clusters, dtype=np.float32)
    
    # Build histogram using bincount
    histogram = np.bincount(visual_words, minlength=n_clusters).astype(np.float32)
    
    # Normalize if requested
    if normalize:
        if norm_type == 'l1':
            total = histogram.sum()
            if total > 0:
                histogram = histogram / total
        elif norm_type == 'l2':
            norm = np.linalg.norm(histogram)
            if norm > 0:
                histogram = histogram / norm
    
    return histogram


def build_bovw_histogram(
    descriptors: np.ndarray,
    vocabulary: BoVWVocabulary,
    normalize: bool = True,
    norm_type: str = 'l2'
) -> np.ndarray:
    """
    Complete pipeline: descriptors -> visual words -> histogram
    
    Args:
        descriptors: Image descriptors (N x 128)
        vocabulary: Trained vocabulary
        normalize: Whether to normalize histogram
        norm_type: Normalization type
        
    Returns:
        BoVW histogram of length K
    """
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(vocabulary.n_clusters, dtype=np.float32)
    
    # Quantize
    visual_words = quantize_descriptors(descriptors, vocabulary)
    
    # Build histogram
    histogram = build_histogram(visual_words, vocabulary.n_clusters, normalize, norm_type)
    
    return histogram


class BoVWEncoder:
    """
    Encoder for converting images to BoVW histograms
    """
    
    def __init__(
        self,
        vocabulary: BoVWVocabulary,
        normalize: bool = True,
        norm_type: str = 'l2'
    ):
        """
        Args:
            vocabulary: Trained vocabulary
            normalize: Whether to normalize histograms
            norm_type: Normalization type ('l1' or 'l2')
        """
        self.vocabulary = vocabulary
        self.normalize = normalize
        self.norm_type = norm_type
    
    def encode(self, descriptors: np.ndarray) -> np.ndarray:
        """
        Encode descriptors to BoVW histogram
        
        Args:
            descriptors: Image descriptors (N x 128)
            
        Returns:
            BoVW histogram
        """
        return build_bovw_histogram(
            descriptors,
            self.vocabulary,
            normalize=self.normalize,
            norm_type=self.norm_type
        )
    
    def encode_batch(self, descriptor_list: List[np.ndarray]) -> np.ndarray:
        """
        Encode a batch of images
        
        Args:
            descriptor_list: List of descriptor arrays
            
        Returns:
            Array of histograms (N x K)
        """
        histograms = []
        for descriptors in tqdm(descriptor_list, desc="Encoding BoVW"):
            hist = self.encode(descriptors)
            histograms.append(hist)
        
        return np.vstack(histograms)
