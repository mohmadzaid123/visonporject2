"""
Dataset handling for Caltech-101
"""
import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import random
from collections import defaultdict

from .utils import setup_logger

logger = setup_logger(__name__)


class Caltech101Dataset:
    """
    Caltech-101 dataset handler
    
    Assumes folder structure:
    dataset_dir/
        class1/
            image1.jpg
            image2.jpg
        class2/
            ...
    """
    
    def __init__(self, dataset_dir: str, seed: int = 42):
        """
        Args:
            dataset_dir: Path to Caltech-101 dataset root
            seed: Random seed for reproducibility
        """
        self.dataset_dir = Path(dataset_dir)
        self.seed = seed
        random.seed(seed)
        
        if not self.dataset_dir.exists():
            raise ValueError(f"Dataset directory not found: {dataset_dir}")
        
        self.images: List[Path] = []
        self.labels: List[str] = []
        self.class_to_images: Dict[str, List[int]] = defaultdict(list)
        self.classes: List[str] = []
        
        self._load_dataset()
        logger.info(f"Loaded {len(self.images)} images from {len(self.classes)} classes")
    
    def _load_dataset(self) -> None:
        """Load all images and their labels"""
        # Valid image extensions
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Iterate through class folders
        class_dirs = sorted([d for d in self.dataset_dir.iterdir() if d.is_dir()])
        
        for class_dir in class_dirs:
            class_name = class_dir.name
            
            # Skip special folders
            if class_name.startswith('.') or class_name == 'tmp':
                continue
            
            # Find all images in this class
            image_files = []
            for ext in valid_exts:
                image_files.extend(list(class_dir.glob(f'*{ext}')))
                image_files.extend(list(class_dir.glob(f'*{ext.upper()}')))
            
            if len(image_files) == 0:
                logger.warning(f"No images found in {class_name}")
                continue
            
            # Add to dataset
            self.classes.append(class_name)
            for img_path in sorted(image_files):
                idx = len(self.images)
                self.images.append(img_path)
                self.labels.append(class_name)
                self.class_to_images[class_name].append(idx)
        
        logger.info(f"Classes: {len(self.classes)}")
        logger.info(f"Total images: {len(self.images)}")
        logger.info(f"Avg images per class: {len(self.images) / max(len(self.classes), 1):.1f}")
    
    def get_all_images(self) -> List[Tuple[Path, str]]:
        """Get all images with their labels"""
        return list(zip(self.images, self.labels))
    
    def get_images_by_class(self, class_name: str) -> List[Path]:
        """Get all images from a specific class"""
        indices = self.class_to_images.get(class_name, [])
        return [self.images[i] for i in indices]
    
    def sample_query_set(self, queries_per_class: int = 5) -> List[Tuple[Path, str]]:
        """
        Sample a query set for evaluation
        
        Args:
            queries_per_class: Number of queries per class
            
        Returns:
            List of (image_path, label) tuples
        """
        query_set = []
        
        for class_name in self.classes:
            images = self.get_images_by_class(class_name)
            
            # Sample up to queries_per_class images
            n_queries = min(queries_per_class, len(images))
            sampled = random.sample(images, n_queries)
            
            for img_path in sampled:
                query_set.append((img_path, class_name))
        
        logger.info(f"Sampled {len(query_set)} queries from {len(self.classes)} classes")
        return query_set
    
    def get_subset(self, max_images: int, stratified: bool = True) -> List[Tuple[Path, str]]:
        """
        Get a subset of the dataset
        
        Args:
            max_images: Maximum number of images
            stratified: If True, sample equally from each class
            
        Returns:
            List of (image_path, label) tuples
        """
        if len(self.images) <= max_images:
            return self.get_all_images()
        
        if stratified:
            per_class = max(1, max_images // len(self.classes))
            subset = []
            
            for class_name in self.classes:
                images = self.get_images_by_class(class_name)
                n_samples = min(per_class, len(images))
                sampled = random.sample(images, n_samples)
                
                for img_path in sampled:
                    subset.append((img_path, class_name))
                    if len(subset) >= max_images:
                        break
                
                if len(subset) >= max_images:
                    break
        else:
            all_data = self.get_all_images()
            subset = random.sample(all_data, max_images)
        
        logger.info(f"Created subset with {len(subset)} images")
        return subset
