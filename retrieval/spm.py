"""
Spatial Pyramid Matching (SPM) implementation
Extends BoVW with spatial information at multiple scales
"""
import numpy as np
from typing import List, Tuple, Optional
from tqdm import tqdm

from .bovw import BoVWVocabulary, quantize_descriptors, build_histogram
from .tfidf import TFIDFWeighter
from .utils import setup_logger

logger = setup_logger(__name__)


class SPMEncoder:
    """
    Spatial Pyramid Matching encoder
    
    Builds multi-level spatial pyramid histograms:
    - Level 0: 1x1 grid (global histogram)
    - Level 1: 2x2 grid (4 cells)
    - Level 2: 4x4 grid (16 cells)
    
    Total cells: 1 + 4 + 16 = 21
    Final dimension: K * 21 (where K is vocabulary size)
    """
    
    def __init__(
        self,
        vocabulary: BoVWVocabulary,
        tfidf_weighter: Optional[TFIDFWeighter] = None,
        levels: List[int] = [0, 1, 2],
        level_weights: Optional[List[float]] = None
    ):
        """
        Args:
            vocabulary: Trained vocabulary
            tfidf_weighter: Optional TF-IDF weighter
            levels: Pyramid levels to use (e.g., [0, 1, 2])
            level_weights: Weights for each level (e.g., [0.25, 0.25, 0.5])
                          If None, uses standard weights
        """
        self.vocabulary = vocabulary
        self.tfidf_weighter = tfidf_weighter
        self.levels = sorted(levels)
        
        # Standard SPM weights as per literature
        if level_weights is None:
            if levels == [0, 1, 2]:
                level_weights = [0.25, 0.25, 0.5]
            else:
                # Equal weights if custom levels
                level_weights = [1.0 / len(levels)] * len(levels)
        
        self.level_weights = level_weights
        
        # Calculate total dimension
        total_cells = sum(4 ** level for level in levels)
        self.total_cells = total_cells
        self.feature_dim = vocabulary.n_clusters * total_cells
        
        logger.info(f"SPM Encoder initialized:")
        logger.info(f"  Levels: {levels}")
        logger.info(f"  Level weights: {level_weights}")
        logger.info(f"  Total cells: {total_cells}")
        logger.info(f"  Feature dimension: {self.feature_dim}")
    
    def _assign_keypoints_to_cells(
        self,
        keypoints: np.ndarray,
        img_shape: Tuple[int, int],
        level: int
    ) -> np.ndarray:
        """
        Assign keypoints to spatial cells at a given level
        
        Args:
            keypoints: Keypoint coordinates (N x 2), format: (x, y)
            img_shape: Image shape (H, W)
            level: Pyramid level (0, 1, or 2)
            
        Returns:
            Cell indices for each keypoint (N,)
        """
        if len(keypoints) == 0:
            return np.array([], dtype=np.int32)
        
        H, W = img_shape
        grid_size = 2 ** level  # 1, 2, or 4
        
        # Compute cell indices
        x_coords = keypoints[:, 0]
        y_coords = keypoints[:, 1]
        
        # Normalize coordinates to [0, 1]
        x_norm = np.clip(x_coords / W, 0, 0.999999)
        y_norm = np.clip(y_coords / H, 0, 0.999999)
        
        # Compute cell indices
        col_idx = (x_norm * grid_size).astype(np.int32)
        row_idx = (y_norm * grid_size).astype(np.int32)
        
        # Flatten to 1D cell index (row-major order)
        cell_idx = row_idx * grid_size + col_idx
        
        return cell_idx
    
    def _build_spm_level(
        self,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
        img_shape: Tuple[int, int],
        level: int
    ) -> np.ndarray:
        """
        Build SPM histogram for a single level
        
        Args:
            keypoints: Keypoint coordinates (N x 2)
            descriptors: Descriptors (N x 128)
            img_shape: Image shape (H, W)
            level: Pyramid level
            
        Returns:
            Concatenated histogram for all cells at this level (grid_cells * K,)
        """
        if descriptors is None or len(descriptors) == 0:
            n_cells = 4 ** level
            return np.zeros(n_cells * self.vocabulary.n_clusters, dtype=np.float32)
        
        # Quantize descriptors to visual words
        visual_words = quantize_descriptors(descriptors, self.vocabulary)
        
        # Assign keypoints to cells
        cell_indices = self._assign_keypoints_to_cells(keypoints, img_shape, level)
        
        # Build histogram for each cell
        n_cells = 4 ** level
        cell_histograms = []
        
        for cell_id in range(n_cells):
            # Get visual words in this cell
            mask = (cell_indices == cell_id)
            cell_words = visual_words[mask]
            
            # Build histogram
            hist = build_histogram(
                cell_words,
                self.vocabulary.n_clusters,
                normalize=False,  # Don't normalize yet
                norm_type='l2'
            )
            cell_histograms.append(hist)
        
        # Concatenate all cell histograms
        level_histogram = np.concatenate(cell_histograms)
        
        return level_histogram
    
    def encode(
        self,
        keypoints: np.ndarray,
        descriptors: np.ndarray,
        img_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Encode image with Spatial Pyramid Matching
        
        Args:
            keypoints: Keypoint coordinates (N x 2)
            descriptors: Descriptors (N x 128)
            img_shape: Image shape (H, W)
            
        Returns:
            SPM feature vector (K * total_cells,)
        """
        all_histograms = []
        
        # Build histogram for each level
        for level in self.levels:
            level_hist = self._build_spm_level(
                keypoints, descriptors, img_shape, level
            )
            all_histograms.append(level_hist)
        
        # Concatenate all levels
        spm_vector = np.concatenate(all_histograms)
        
        # Apply TF-IDF if available
        # Note: We apply TF-IDF using the global IDF computed over DB
        # Each cell histogram gets weighted by the same global IDF
        if self.tfidf_weighter is not None:
            # Apply IDF element-wise
            # Expand idf to match the concatenated structure
            expanded_idf = np.tile(self.tfidf_weighter.idf, self.total_cells)
            spm_vector = spm_vector * expanded_idf
        
        # Apply level weights
        # Weight each level according to the pyramid scheme
        weighted_vector = np.zeros_like(spm_vector)
        offset = 0
        
        for level, weight in zip(self.levels, self.level_weights):
            n_cells = 4 ** level
            level_size = n_cells * self.vocabulary.n_clusters
            weighted_vector[offset:offset + level_size] = spm_vector[offset:offset + level_size] * weight
            offset += level_size
        
        # L2 normalize the final vector
        norm = np.linalg.norm(weighted_vector)
        if norm > 0:
            weighted_vector = weighted_vector / norm
        
        return weighted_vector
    
    def encode_batch(
        self,
        keypoints_list: List[np.ndarray],
        descriptors_list: List[np.ndarray],
        img_shapes: List[Tuple[int, int]]
    ) -> np.ndarray:
        """
        Encode a batch of images
        
        Args:
            keypoints_list: List of keypoint arrays
            descriptors_list: List of descriptor arrays
            img_shapes: List of image shapes
            
        Returns:
            SPM feature vectors (N x feature_dim)
        """
        spm_vectors = []
        
        for kp, desc, shape in tqdm(
            zip(keypoints_list, descriptors_list, img_shapes),
            desc="Encoding SPM",
            total=len(keypoints_list)
        ):
            vector = self.encode(kp, desc, shape)
            spm_vectors.append(vector)
        
        return np.vstack(spm_vectors)
