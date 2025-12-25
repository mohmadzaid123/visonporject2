"""
Evaluation metrics for image retrieval
"""
import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict

from .utils import setup_logger

logger = setup_logger(__name__)


def precision_at_k(
    retrieved_labels: List[str],
    query_label: str,
    k: int
) -> float:
    """
    Compute Precision@K
    
    Args:
        retrieved_labels: Labels of retrieved images (ranked)
        query_label: Label of query image
        k: Number of top results to consider
        
    Returns:
        Precision@K score
    """
    if k <= 0 or len(retrieved_labels) == 0:
        return 0.0
    
    top_k = retrieved_labels[:k]
    relevant = sum(1 for label in top_k if label == query_label)
    
    return relevant / k


def recall_at_k(
    retrieved_labels: List[str],
    query_label: str,
    k: int,
    total_relevant: int
) -> float:
    """
    Compute Recall@K
    
    Args:
        retrieved_labels: Labels of retrieved images (ranked)
        query_label: Label of query image
        k: Number of top results to consider
        total_relevant: Total number of relevant images in database
        
    Returns:
        Recall@K score
    """
    if k <= 0 or total_relevant == 0:
        return 0.0
    
    top_k = retrieved_labels[:k]
    relevant = sum(1 for label in top_k if label == query_label)
    
    return relevant / total_relevant


def average_precision(
    retrieved_labels: List[str],
    query_label: str
) -> float:
    """
    Compute Average Precision (AP)
    
    AP = (1/R) * sum_{k=1}^{N} P(k) * rel(k)
    where R is total number of relevant items,
          P(k) is precision at rank k,
          rel(k) is 1 if item at rank k is relevant, 0 otherwise
    
    Args:
        retrieved_labels: Labels of retrieved images (ranked)
        query_label: Label of query image
        
    Returns:
        Average Precision score
    """
    if len(retrieved_labels) == 0:
        return 0.0
    
    # Count total relevant items
    total_relevant = sum(1 for label in retrieved_labels if label == query_label)
    
    if total_relevant == 0:
        return 0.0
    
    # Compute AP
    ap = 0.0
    num_relevant = 0
    
    for k, label in enumerate(retrieved_labels, start=1):
        if label == query_label:
            num_relevant += 1
            precision_k = num_relevant / k
            ap += precision_k
    
    ap /= total_relevant
    
    return ap


def mean_average_precision(
    all_retrieved_labels: List[List[str]],
    all_query_labels: List[str]
) -> float:
    """
    Compute Mean Average Precision (mAP)
    
    Args:
        all_retrieved_labels: List of retrieved label lists for all queries
        all_query_labels: List of query labels
        
    Returns:
        mAP score
    """
    if len(all_retrieved_labels) == 0:
        return 0.0
    
    aps = []
    for retrieved_labels, query_label in zip(all_retrieved_labels, all_query_labels):
        ap = average_precision(retrieved_labels, query_label)
        aps.append(ap)
    
    return np.mean(aps)


def evaluate_retrieval(
    all_retrieved_labels: List[List[str]],
    all_query_labels: List[str],
    k_values: List[int] = [1, 5, 10]
) -> Dict[str, float]:
    """
    Comprehensive retrieval evaluation
    
    Args:
        all_retrieved_labels: List of retrieved label lists for all queries
        all_query_labels: List of query labels
        k_values: K values for Precision@K
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Compute Precision@K for each K
    for k in k_values:
        precisions = []
        for retrieved_labels, query_label in zip(all_retrieved_labels, all_query_labels):
            p_k = precision_at_k(retrieved_labels, query_label, k)
            precisions.append(p_k)
        
        metrics[f'P@{k}'] = np.mean(precisions)
    
    # Compute Recall@K for each K
    for k in k_values:
        recalls = []
        for retrieved_labels, query_label in zip(all_retrieved_labels, all_query_labels):
            # Count total relevant in retrieved list (full database)
            total_relevant = sum(1 for label in retrieved_labels if label == query_label)
            r_k = recall_at_k(retrieved_labels, query_label, k, total_relevant)
            recalls.append(r_k)
        
        metrics[f'R@{k}'] = np.mean(recalls)
    
    # Compute mAP
    metrics['mAP'] = mean_average_precision(all_retrieved_labels, all_query_labels)
    
    return metrics


def compute_class_based_metrics(
    all_retrieved_labels: List[List[str]],
    all_query_labels: List[str],
    k: int = 10
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-class metrics
    
    Args:
        all_retrieved_labels: List of retrieved label lists for all queries
        all_query_labels: List of query labels
        k: K value for metrics
        
    Returns:
        Dictionary mapping class name to metrics
    """
    class_metrics = defaultdict(lambda: {'ap': [], 'p_k': []})
    
    for retrieved_labels, query_label in zip(all_retrieved_labels, all_query_labels):
        # AP
        ap = average_precision(retrieved_labels, query_label)
        class_metrics[query_label]['ap'].append(ap)
        
        # Precision@K
        p_k = precision_at_k(retrieved_labels, query_label, k)
        class_metrics[query_label]['p_k'].append(p_k)
    
    # Average per class
    result = {}
    for class_name, values in class_metrics.items():
        result[class_name] = {
            'mAP': np.mean(values['ap']),
            f'P@{k}': np.mean(values['p_k']),
            'n_queries': len(values['ap'])
        }
    
    return result


def format_metrics_table(metrics: Dict[str, float]) -> str:
    """
    Format metrics as a readable table string
    
    Args:
        metrics: Dictionary of metrics
        
    Returns:
        Formatted string
    """
    lines = ["=" * 50]
    lines.append("RETRIEVAL METRICS")
    lines.append("=" * 50)
    
    for key, value in sorted(metrics.items()):
        lines.append(f"{key:20s}: {value:.4f}")
    
    lines.append("=" * 50)
    
    return "\n".join(lines)
