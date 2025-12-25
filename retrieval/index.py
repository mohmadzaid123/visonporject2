"""
Index building and retrieval functionality
"""
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import time
from tqdm import tqdm

from .utils import (
    setup_logger, ensure_dir, save_json, load_json,
    save_numpy, load_numpy, Timer
)
from .tfidf import compute_cosine_similarity

logger = setup_logger(__name__)


class RetrievalIndex:
    """
    Index for image retrieval
    
    Stores:
    - Image paths and labels
    - Feature vectors for all database images
    - Metadata for the index
    """
    
    def __init__(
        self,
        method: str,
        feature_dim: int,
        vocab_size: Optional[int] = None
    ):
        """
        Args:
            method: Retrieval method name (e.g., 'bovw', 'tfidf', 'spm', 'color')
            feature_dim: Dimension of feature vectors
            vocab_size: Vocabulary size (for BoVW methods)
        """
        self.method = method
        self.feature_dim = feature_dim
        self.vocab_size = vocab_size
        
        self.image_paths: List[Path] = []
        self.labels: List[str] = []
        self.vectors: Optional[np.ndarray] = None
        
        logger.info(f"RetrievalIndex initialized: method={method}, dim={feature_dim}")
    
    def add_images(
        self,
        image_paths: List[Path],
        labels: List[str],
        vectors: np.ndarray
    ) -> None:
        """
        Add images to the index
        
        Args:
            image_paths: List of image paths
            labels: List of image labels
            vectors: Feature vectors (N x D)
        """
        if len(image_paths) != len(labels) or len(image_paths) != len(vectors):
            raise ValueError("Length mismatch in image_paths, labels, and vectors")
        
        self.image_paths = image_paths
        self.labels = labels
        self.vectors = vectors
        
        logger.info(f"Added {len(image_paths)} images to index")
        logger.info(f"Vector shape: {vectors.shape}")
    
    def query(
        self,
        query_vector: np.ndarray,
        topk: int = 10,
        exclude_idx: Optional[int] = None
    ) -> Tuple[List[int], List[float]]:
        """
        Query the index
        
        Args:
            query_vector: Query feature vector (D,)
            topk: Number of results to return
            exclude_idx: Index to exclude from results (e.g., query itself)
            
        Returns:
            Tuple of (indices, scores)
        """
        if self.vectors is None or len(self.vectors) == 0:
            return [], []
        
        # Compute similarities
        similarities = compute_cosine_similarity(query_vector, self.vectors)
        
        # Exclude query if needed
        if exclude_idx is not None:
            similarities[exclude_idx] = -np.inf
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:topk]
        top_scores = similarities[top_indices]
        
        return top_indices.tolist(), top_scores.tolist()
    
    def save(self, index_dir: Path) -> None:
        """
        Save index to disk
        
        Args:
            index_dir: Directory to save index
        """
        index_dir = Path(index_dir)
        ensure_dir(index_dir)
        
        # Save image list
        image_list = [str(p) for p in self.image_paths]
        save_json(image_list, index_dir / "image_list.json")
        
        # Save labels
        save_json(self.labels, index_dir / "labels.json")
        
        # Save vectors
        save_numpy(self.vectors, index_dir / "vectors.npy")
        
        # Save metadata
        metadata = {
            'method': self.method,
            'feature_dim': self.feature_dim,
            'vocab_size': self.vocab_size,
            'n_images': len(self.image_paths)
        }
        save_json(metadata, index_dir / "metadata.json")
        
        logger.info(f"Index saved to {index_dir}")
    
    @classmethod
    def load(cls, index_dir: Path) -> 'RetrievalIndex':
        """
        Load index from disk
        
        Args:
            index_dir: Directory containing index
            
        Returns:
            Loaded index
        """
        index_dir = Path(index_dir)
        
        # Load metadata
        metadata = load_json(index_dir / "metadata.json")
        
        # Create index
        index = cls(
            method=metadata['method'],
            feature_dim=metadata['feature_dim'],
            vocab_size=metadata.get('vocab_size')
        )
        
        # Load data
        image_list = load_json(index_dir / "image_list.json")
        index.image_paths = [Path(p) for p in image_list]
        index.labels = load_json(index_dir / "labels.json")
        index.vectors = load_numpy(index_dir / "vectors.npy")
        
        logger.info(f"Index loaded from {index_dir}")
        logger.info(f"Loaded {len(index.image_paths)} images")
        
        return index
    
    def get_label_for_path(self, image_path: Path) -> Optional[str]:
        """Get label for a given image path"""
        try:
            idx = self.image_paths.index(image_path)
            return self.labels[idx]
        except ValueError:
            return None
    
    def get_index_for_path(self, image_path: Path) -> Optional[int]:
        """Get index for a given image path"""
        # Normalize paths for comparison (resolve to absolute)
        try:
            query_path_resolved = Path(image_path).resolve()
        except:
            query_path_resolved = Path(image_path)
        
        # Try exact match first
        try:
            return self.image_paths.index(image_path)
        except ValueError:
            pass
        
        # Try resolved path comparison
        for idx, db_path in enumerate(self.image_paths):
            try:
                db_path_resolved = Path(db_path).resolve()
                if query_path_resolved == db_path_resolved:
                    return idx
            except:
                pass
        
        # Try string comparison as last resort
        query_str = str(image_path).replace('\\', '/')
        for idx, db_path in enumerate(self.image_paths):
            db_str = str(db_path).replace('\\', '/')
            if query_str == db_str or query_str.endswith(db_str) or db_str.endswith(query_str):
                return idx
        
        return None


def rank_database(
    query_vector: np.ndarray,
    db_vectors: np.ndarray,
    db_labels: List[str],
    topk: Optional[int] = None,
    exclude_idx: Optional[int] = None
) -> Tuple[List[int], List[str], List[float]]:
    """
    Rank database images by similarity to query
    
    Args:
        query_vector: Query feature vector
        db_vectors: Database feature vectors
        db_labels: Database labels
        topk: Number of top results (None for all)
        exclude_idx: Index to exclude from results
        
    Returns:
        Tuple of (indices, labels, scores)
    """
    # Compute similarities
    similarities = compute_cosine_similarity(query_vector, db_vectors)
    
    # Exclude if needed
    if exclude_idx is not None:
        similarities[exclude_idx] = -np.inf
    
    # Sort by similarity (descending)
    ranked_indices = np.argsort(similarities)[::-1]
    
    if topk is not None:
        ranked_indices = ranked_indices[:topk]
    
    ranked_labels = [db_labels[i] for i in ranked_indices]
    ranked_scores = similarities[ranked_indices].tolist()
    
    return ranked_indices.tolist(), ranked_labels, ranked_scores


def benchmark_query_speed(
    index: RetrievalIndex,
    n_queries: int = 100
) -> Dict[str, float]:
    """
    Benchmark query speed
    
    Args:
        index: Retrieval index
        n_queries: Number of queries to test
        
    Returns:
        Dictionary of timing statistics
    """
    if len(index.vectors) == 0:
        return {'avg_query_time': 0.0}
    
    # Sample random queries
    n_queries = min(n_queries, len(index.vectors))
    query_indices = np.random.choice(len(index.vectors), n_queries, replace=False)
    
    query_times = []
    
    for idx in query_indices:
        query_vec = index.vectors[idx]
        
        with Timer() as t:
            index.query(query_vec, topk=10, exclude_idx=idx)
        
        query_times.append(t.elapsed)
    
    return {
        'avg_query_time': np.mean(query_times),
        'std_query_time': np.std(query_times),
        'min_query_time': np.min(query_times),
        'max_query_time': np.max(query_times)
    }
