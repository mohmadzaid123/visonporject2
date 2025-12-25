"""
TF-IDF weighting for BoVW histograms
"""
import numpy as np
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from .utils import setup_logger, save_numpy, load_numpy

logger = setup_logger(__name__)


def compute_idf(
    histograms: np.ndarray,
    smooth: bool = True
) -> np.ndarray:
    """
    Compute IDF (Inverse Document Frequency) weights
    
    IDF formula: idf = log((N + 1) / (df + 1)) + 1
    where N = number of documents, df = document frequency for each word
    
    Args:
        histograms: BoVW histograms (N x K), can be raw counts or normalized
        smooth: Use smoothing in IDF calculation
        
    Returns:
        IDF weights (K,)
    """
    N = len(histograms)  # Number of documents (images)
    
    # Document frequency: number of images containing each visual word
    # A word is "present" if its count > 0
    df = np.sum(histograms > 0, axis=0)  # (K,)
    
    if smooth:
        # Smoothed IDF: log((N + 1) / (df + 1)) + 1
        idf = np.log((N + 1) / (df + 1)) + 1.0
    else:
        # Standard IDF: log(N / df)
        # Add small epsilon to avoid division by zero
        idf = np.log(N / (df + 1e-10))
    
    logger.info(f"Computed IDF for {N} documents, vocabulary size {len(idf)}")
    logger.info(f"IDF stats: min={idf.min():.3f}, max={idf.max():.3f}, mean={idf.mean():.3f}")
    
    return idf.astype(np.float32)


def apply_tfidf(
    histogram: np.ndarray,
    idf: np.ndarray,
    normalize: bool = True
) -> np.ndarray:
    """
    Apply TF-IDF weighting to a BoVW histogram
    
    Args:
        histogram: BoVW histogram (K,) - can be raw counts or normalized counts
        idf: IDF weights (K,)
        normalize: L2 normalize the final vector
        
    Returns:
        TF-IDF weighted vector (K,)
    """
    # TF-IDF = tf * idf
    # tf can be raw counts or normalized counts (we use raw counts as per spec)
    tfidf = histogram * idf
    
    # L2 normalize for cosine similarity
    if normalize:
        norm = np.linalg.norm(tfidf)
        if norm > 0:
            tfidf = tfidf / norm
    
    return tfidf


class TFIDFWeighter:
    """
    TF-IDF weighter for BoVW histograms
    """
    
    def __init__(self, idf: Optional[np.ndarray] = None):
        """
        Args:
            idf: Pre-computed IDF weights. If None, must call fit() first.
        """
        self.idf = idf
        self.is_fitted = idf is not None
    
    def fit(self, histograms: np.ndarray) -> 'TFIDFWeighter':
        """
        Compute IDF weights from database histograms
        
        Args:
            histograms: Database BoVW histograms (N x K)
            
        Returns:
            Self
        """
        logger.info("Computing IDF weights...")
        self.idf = compute_idf(histograms, smooth=True)
        self.is_fitted = True
        return self
    
    def transform(self, histogram: np.ndarray, normalize: bool = True) -> np.ndarray:
        """
        Apply TF-IDF weighting to a single histogram
        
        Args:
            histogram: BoVW histogram (K,)
            normalize: L2 normalize result
            
        Returns:
            TF-IDF weighted vector (K,)
        """
        if not self.is_fitted:
            raise ValueError("TFIDFWeighter not fitted yet!")
        
        return apply_tfidf(histogram, self.idf, normalize=normalize)
    
    def transform_batch(
        self,
        histograms: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Apply TF-IDF weighting to multiple histograms
        
        Args:
            histograms: BoVW histograms (N x K)
            normalize: L2 normalize results
            
        Returns:
            TF-IDF weighted vectors (N x K)
        """
        if not self.is_fitted:
            raise ValueError("TFIDFWeighter not fitted yet!")
        
        tfidf_vectors = []
        for hist in tqdm(histograms, desc="Applying TF-IDF"):
            tfidf = self.transform(hist, normalize=normalize)
            tfidf_vectors.append(tfidf)
        
        return np.vstack(tfidf_vectors)
    
    def save(self, filepath: Path) -> None:
        """Save IDF weights to disk"""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted TFIDFWeighter")
        
        save_numpy(self.idf, filepath)
        logger.info(f"IDF weights saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Path) -> 'TFIDFWeighter':
        """Load IDF weights from disk"""
        idf = load_numpy(filepath)
        logger.info(f"IDF weights loaded from {filepath}")
        return cls(idf=idf)


def compute_cosine_similarity(
    query_vector: np.ndarray,
    db_vectors: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity between query and database vectors
    
    For L2-normalized vectors, cosine similarity = dot product
    
    Args:
        query_vector: Query vector (D,)
        db_vectors: Database vectors (N x D)
        
    Returns:
        Similarity scores (N,)
    """
    # Ensure vectors are 2D
    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)
    
    # Dot product (equivalent to cosine for L2-normalized vectors)
    similarities = np.dot(db_vectors, query_vector.T).flatten()
    
    return similarities
