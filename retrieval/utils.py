"""
Utility functions for the retrieval system
"""
import os
import json
import pickle
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


def setup_logger(name: str = "retrieval", level: int = logging.INFO) -> logging.Logger:
    """Setup a logger with consistent formatting"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, filepath: Path) -> None:
    """Save data as JSON"""
    import numpy as np
    
    def convert_types(obj):
        """Convert numpy types to native Python types"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    # Convert any numpy types in data
    if isinstance(data, dict):
        data = {k: convert_types(v) for k, v in data.items()}
    elif isinstance(data, list):
        data = [convert_types(item) for item in data]
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: Path) -> Any:
    """Load JSON data"""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: Path) -> None:
    """Save data as pickle"""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(filepath: Path) -> Any:
    """Load pickle data"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_numpy(data: np.ndarray, filepath: Path) -> None:
    """Save numpy array"""
    np.save(filepath, data)


def load_numpy(filepath: Path) -> np.ndarray:
    """Load numpy array"""
    return np.load(filepath)


def get_cache_path(cache_dir: Path, filename: str, create_dir: bool = True) -> Path:
    """Get a cache file path"""
    cache_dir = Path(cache_dir)
    if create_dir:
        ensure_dir(cache_dir)
    return cache_dir / filename


def file_exists(filepath: Path) -> bool:
    """Check if file exists"""
    return Path(filepath).exists()


class Timer:
    """Simple timer context manager"""
    def __init__(self):
        self.start_time = None
        self.elapsed = 0
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        import time
        self.elapsed = time.time() - self.start_time


def batch_iterator(iterable: List, batch_size: int):
    """Yield batches from an iterable"""
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]
