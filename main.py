"""
Main CLI for Image Retrieval System
Supports: build_index, query, evaluate
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import time
from tqdm import tqdm
import random

from retrieval.utils import setup_logger, ensure_dir, save_json, Timer
from retrieval.dataset import Caltech101Dataset
from retrieval.sift import SIFTExtractor
from retrieval.bovw import BoVWVocabulary, BoVWEncoder, gather_descriptors_for_vocab
from retrieval.tfidf import TFIDFWeighter
from retrieval.spm import SPMEncoder
from retrieval.color_hist import ColorHistogramExtractor, compute_histogram_similarity
from retrieval.index import RetrievalIndex, rank_database
from retrieval.metrics import evaluate_retrieval, format_metrics_table
from retrieval.montage import create_retrieval_montage

logger = setup_logger(__name__)


def build_index_command(args):
    """Build retrieval index"""
    logger.info("=" * 70)
    logger.info("BUILDING RETRIEVAL INDEX")
    logger.info("=" * 70)
    logger.info(f"Dataset: {args.dataset_dir}")
    logger.info(f"Method: {args.method}")
    logger.info(f"Output: {args.out_dir}")
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directories
    out_dir = Path(args.out_dir)
    vocab_dir = ensure_dir(out_dir / "vocab")
    features_dir = ensure_dir(out_dir / "features")
    index_dir = ensure_dir(out_dir / "index")
    
    # Load dataset
    logger.info("\nLoading dataset...")
    dataset = Caltech101Dataset(args.dataset_dir, seed=args.seed)
    all_images = dataset.get_all_images()
    
    logger.info(f"Total images: {len(all_images)}")
    logger.info(f"Classes: {len(dataset.classes)}")
    
    # Build index based on method
    if args.method == 'color':
        build_color_index(args, all_images, index_dir)
    
    elif args.method in ['bovw', 'tfidf', 'spm']:
        build_sift_based_index(args, dataset, all_images, vocab_dir, features_dir, index_dir)
    
    else:
        logger.error(f"Unknown method: {args.method}")
        sys.exit(1)
    
    logger.info("\n" + "=" * 70)
    logger.info("INDEX BUILDING COMPLETE")
    logger.info("=" * 70)


def build_color_index(args, all_images, index_dir):
    """Build color histogram index"""
    logger.info("\nBuilding COLOR HISTOGRAM index...")
    
    # Create extractor
    extractor = ColorHistogramExtractor(
        color_space='hsv',
        bins=(32, 32, 8),
        max_side=args.max_side
    )
    
    # Extract features
    logger.info("Extracting color histograms...")
    image_paths = [img_path for img_path, _ in all_images]
    labels = [label for _, label in all_images]
    
    vectors = extractor.extract_batch(image_paths)
    
    # Create and save index
    index = RetrievalIndex(
        method='color',
        feature_dim=extractor.feature_dim,
        vocab_size=None
    )
    index.add_images(image_paths, labels, vectors)
    index.save(index_dir)


def build_sift_based_index(args, dataset, all_images, vocab_dir, features_dir, index_dir):
    """Build SIFT-based index (BoVW, TF-IDF, or SPM)"""
    
    # Create SIFT extractor
    logger.info(f"\nCreating SIFT extractor (RootSIFT={args.use_rootsift})...")
    sift_extractor = SIFTExtractor(
        nfeatures=args.sift_nfeatures,
        contrastThreshold=args.sift_contrast_threshold,
        edgeThreshold=args.sift_edge_threshold,
        use_rootsift=args.use_rootsift,
        max_side=args.max_side
    )
    
    # Check if vocabulary exists
    vocab_path = vocab_dir / f"kmeans_k{args.k}.pkl"
    
    if vocab_path.exists() and not args.rebuild_vocab:
        logger.info(f"\nLoading existing vocabulary from {vocab_path}")
        vocabulary = BoVWVocabulary.load(vocab_path)
    else:
        logger.info("\nTraining vocabulary...")
        vocabulary = train_vocabulary(
            args, dataset, sift_extractor, vocab_path
        )
    
    # Extract features for all images
    logger.info("\nExtracting features for all images...")
    all_descriptors = []
    all_keypoints = []
    all_img_shapes = []
    valid_images = []
    valid_labels = []
    
    for img_path, label in tqdm(all_images, desc="Extracting SIFT"):
        kp, desc, img_shape = sift_extractor.extract(img_path)
        
        if desc is None or len(desc) == 0:
            logger.warning(f"No features extracted for {img_path}")
            # Use empty arrays
            desc = np.zeros((0, 128), dtype=np.float32)
            kp = np.zeros((0, 2), dtype=np.float32)
        
        all_descriptors.append(desc)
        all_keypoints.append(kp)
        all_img_shapes.append(img_shape)
        valid_images.append(img_path)
        valid_labels.append(label)
    
    logger.info(f"Extracted features from {len(valid_images)} images")
    logger.info(f"Avg descriptors per image: {np.mean([len(d) for d in all_descriptors]):.1f}")
    
    # Encode based on method
    if args.method == 'bovw':
        logger.info("\nEncoding BoVW histograms...")
        encoder = BoVWEncoder(vocabulary, normalize=True, norm_type='l2')
        vectors = encoder.encode_batch(all_descriptors)
        feature_dim = vocabulary.n_clusters
    
    elif args.method == 'tfidf':
        logger.info("\nEncoding BoVW histograms...")
        encoder = BoVWEncoder(vocabulary, normalize=False, norm_type='l2')
        histograms = encoder.encode_batch(all_descriptors)
        
        logger.info("Computing TF-IDF weights...")
        tfidf_weighter = TFIDFWeighter()
        tfidf_weighter.fit(histograms)
        
        # Save IDF
        idf_path = index_dir / "idf.npy"
        tfidf_weighter.save(idf_path)
        
        # Transform to TF-IDF vectors
        vectors = tfidf_weighter.transform_batch(histograms, normalize=True)
        feature_dim = vocabulary.n_clusters
    
    elif args.method == 'spm':
        logger.info("\nComputing TF-IDF weights...")
        # First compute raw histograms for IDF
        encoder = BoVWEncoder(vocabulary, normalize=False, norm_type='l2')
        histograms = encoder.encode_batch(all_descriptors)
        
        tfidf_weighter = TFIDFWeighter()
        tfidf_weighter.fit(histograms)
        
        # Save IDF
        idf_path = index_dir / "idf.npy"
        tfidf_weighter.save(idf_path)
        
        logger.info("Encoding SPM features...")
        spm_encoder = SPMEncoder(
            vocabulary,
            tfidf_weighter=tfidf_weighter,
            levels=[0, 1, 2],
            level_weights=[0.25, 0.25, 0.5]
        )
        
        vectors = spm_encoder.encode_batch(
            all_keypoints,
            all_descriptors,
            all_img_shapes
        )
        feature_dim = spm_encoder.feature_dim
    
    # Create and save index
    logger.info("\nSaving index...")
    index = RetrievalIndex(
        method=args.method,
        feature_dim=feature_dim,
        vocab_size=args.k
    )
    index.add_images(valid_images, valid_labels, vectors)
    index.save(index_dir)
    
    logger.info(f"Index saved with {len(valid_images)} images")
    logger.info(f"Feature dimension: {feature_dim}")


def train_vocabulary(args, dataset, sift_extractor, vocab_path):
    """Train BoVW vocabulary"""
    
    # Get subset for vocabulary training
    vocab_images = dataset.get_subset(
        max_images=args.max_images_for_vocab,
        stratified=True
    )
    
    logger.info(f"Using {len(vocab_images)} images for vocabulary training")
    
    # Extract descriptors
    descriptor_list = []
    for img_path, _ in tqdm(vocab_images, desc="Extracting for vocab"):
        _, desc, _ = sift_extractor.extract(img_path)
        if desc is not None and len(desc) > 0:
            descriptor_list.append((desc, str(img_path)))
    
    logger.info(f"Extracted descriptors from {len(descriptor_list)} images")
    
    # Gather and subsample descriptors
    all_descriptors = gather_descriptors_for_vocab(
        descriptor_list,
        max_descriptors_total=args.max_descriptors_total,
        max_per_image=None
    )
    
    # Train vocabulary
    vocabulary = BoVWVocabulary(
        n_clusters=args.k,
        batch_size=1000,
        use_minibatch=True,
        random_state=args.seed
    )
    vocabulary.fit(all_descriptors)
    
    # Save vocabulary
    vocabulary.save(vocab_path)
    
    return vocabulary


def query_command(args):
    """Query a single image"""
    logger.info("=" * 70)
    logger.info("QUERYING IMAGE")
    logger.info("=" * 70)
    
    # Load index
    index_dir = Path(args.index_dir) / "index"
    logger.info(f"Loading index from {index_dir}...")
    index = RetrievalIndex.load(index_dir)
    
    query_path = Path(args.query_img)
    if not query_path.exists():
        logger.error(f"Query image not found: {query_path}")
        sys.exit(1)
    
    logger.info(f"Query image: {query_path}")
    
    # Extract query features based on method
    logger.info("Extracting query features...")
    
    with Timer() as extract_timer:
        if index.method == 'color':
            extractor = ColorHistogramExtractor(color_space='hsv', bins=(32, 32, 8))
            query_vector = extractor.extract(query_path)
        
        else:
            # Load vocabulary and other components
            vocab_path = Path(args.index_dir) / "vocab" / f"kmeans_k{index.vocab_size}.pkl"
            vocabulary = BoVWVocabulary.load(vocab_path)
            
            sift_extractor = SIFTExtractor(use_rootsift=True)
            kp, desc, img_shape = sift_extractor.extract(query_path)
            
            if desc is None or len(desc) == 0:
                logger.error("No features extracted from query image!")
                sys.exit(1)
            
            if index.method == 'bovw':
                encoder = BoVWEncoder(vocabulary, normalize=True, norm_type='l2')
                query_vector = encoder.encode(desc)
            
            elif index.method == 'tfidf':
                encoder = BoVWEncoder(vocabulary, normalize=False, norm_type='l2')
                hist = encoder.encode(desc)
                
                idf_path = index_dir / "idf.npy"
                tfidf_weighter = TFIDFWeighter.load(idf_path)
                query_vector = tfidf_weighter.transform(hist, normalize=True)
            
            elif index.method == 'spm':
                idf_path = index_dir / "idf.npy"
                tfidf_weighter = TFIDFWeighter.load(idf_path)
                
                spm_encoder = SPMEncoder(
                    vocabulary,
                    tfidf_weighter=tfidf_weighter,
                    levels=[0, 1, 2],
                    level_weights=[0.25, 0.25, 0.5]
                )
                
                query_vector = spm_encoder.encode(kp, desc, img_shape)
    
    logger.info(f"Feature extraction time: {extract_timer.elapsed:.4f}s")
    
    # Query index
    logger.info(f"Querying index (top-{args.topk})...")
    
    with Timer() as query_timer:
        top_indices, top_scores = index.query(query_vector, topk=args.topk)
    
    logger.info(f"Query time: {query_timer.elapsed:.4f}s")
    
    # Display results
    logger.info("\nTop results:")
    for i, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
        img_path = index.image_paths[idx]
        label = index.labels[idx]
        logger.info(f"  {i}. {img_path.name} (class={label}, score={score:.4f})")
    
    # Save montage if requested
    if args.save_montage:
        out_dir = Path(args.index_dir) / "results" / "queries"
        ensure_dir(out_dir)
        
        montage_path = out_dir / f"{query_path.stem}_top{args.topk}.png"
        
        retrieved_paths = [index.image_paths[i] for i in top_indices]
        
        create_retrieval_montage(
            query_path,
            retrieved_paths,
            top_scores,
            montage_path,
            max_results=args.topk
        )
        
        logger.info(f"\nMontage saved to {montage_path}")


def evaluate_command(args):
    """Evaluate retrieval system"""
    logger.info("=" * 70)
    logger.info("EVALUATING RETRIEVAL SYSTEM")
    logger.info("=" * 70)
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset = Caltech101Dataset(args.dataset_dir, seed=args.seed)
    
    # Sample query set
    logger.info(f"Sampling {args.queries_per_class} queries per class...")
    query_set = dataset.sample_query_set(queries_per_class=args.queries_per_class)
    logger.info(f"Total queries: {len(query_set)}")
    
    # Load index
    index_dir = Path(args.index_dir) / "index"
    logger.info(f"Loading index from {index_dir}...")
    index = RetrievalIndex.load(index_dir)
    
    # Load components based on method
    if index.method != 'color':
        vocab_path = Path(args.index_dir) / "vocab" / f"kmeans_k{index.vocab_size}.pkl"
        vocabulary = BoVWVocabulary.load(vocab_path)
        sift_extractor = SIFTExtractor(use_rootsift=True)
        
        if index.method in ['tfidf', 'spm']:
            idf_path = index_dir / "idf.npy"
            tfidf_weighter = TFIDFWeighter.load(idf_path)
    
    # Evaluate each query
    logger.info("\nRunning queries...")
    all_retrieved_labels = []
    all_query_labels = []
    extraction_times = []
    query_times = []
    
    for query_path, query_label in tqdm(query_set, desc="Evaluating"):
        # Extract features
        with Timer() as extract_timer:
            if index.method == 'color':
                extractor = ColorHistogramExtractor(color_space='hsv', bins=(32, 32, 8))
                query_vector = extractor.extract(query_path)
            
            else:
                kp, desc, img_shape = sift_extractor.extract(query_path)
                
                if desc is None or len(desc) == 0:
                    desc = np.zeros((0, 128), dtype=np.float32)
                    kp = np.zeros((0, 2), dtype=np.float32)
                
                if index.method == 'bovw':
                    encoder = BoVWEncoder(vocabulary, normalize=True, norm_type='l2')
                    query_vector = encoder.encode(desc)
                
                elif index.method == 'tfidf':
                    encoder = BoVWEncoder(vocabulary, normalize=False, norm_type='l2')
                    hist = encoder.encode(desc)
                    query_vector = tfidf_weighter.transform(hist, normalize=True)
                
                elif index.method == 'spm':
                    spm_encoder = SPMEncoder(
                        vocabulary,
                        tfidf_weighter=tfidf_weighter,
                        levels=[0, 1, 2],
                        level_weights=[0.25, 0.25, 0.5]
                    )
                    query_vector = spm_encoder.encode(kp, desc, img_shape)
        
        extraction_times.append(extract_timer.elapsed)
        
        # Query
        with Timer() as q_timer:
            # Exclude query itself from results
            query_idx = index.get_index_for_path(query_path)
            
            # Get ranked list
            indices, labels, scores = rank_database(
                query_vector,
                index.vectors,
                index.labels,
                topk=None,  # All results for AP computation
                exclude_idx=query_idx
            )
        
        query_times.append(q_timer.elapsed)
        
        all_retrieved_labels.append(labels)
        all_query_labels.append(query_label)
        
        # Save montage for first N queries
        if args.save_montages and len(all_query_labels) <= args.n_montages:
            out_dir = Path(args.index_dir) / "results" / "montages"
            ensure_dir(out_dir)
            
            montage_path = out_dir / f"query_{len(all_query_labels):04d}_{query_path.stem}.png"
            retrieved_paths = [index.image_paths[i] for i in indices[:args.topk]]
            
            create_retrieval_montage(
                query_path,
                retrieved_paths,
                scores[:args.topk],
                montage_path,
                max_results=args.topk
            )
    
    # Compute metrics
    logger.info("\nComputing metrics...")
    metrics = evaluate_retrieval(
        all_retrieved_labels,
        all_query_labels,
        k_values=[1, 5, 10]
    )
    
    # Add timing metrics
    metrics['avg_extraction_time'] = np.mean(extraction_times)
    metrics['avg_query_time'] = np.mean(query_times)
    metrics['avg_total_time'] = np.mean(extraction_times) + np.mean(query_times)
    
    # Print metrics
    logger.info("\n" + format_metrics_table(metrics))
    
    # Save results
    if args.save_csv:
        out_dir = Path(args.index_dir) / "results"
        ensure_dir(out_dir)
        
        csv_path = out_dir / f"metrics_{index.method}_k{index.vocab_size}.csv"
        md_path = out_dir / f"summary_{index.method}_k{index.vocab_size}.md"
        
        # Save CSV
        import csv
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for key, value in metrics.items():
                writer.writerow([key, f'{value:.6f}'])
        
        logger.info(f"Metrics saved to {csv_path}")
        
        # Save Markdown summary
        with open(md_path, 'w') as f:
            f.write(f"# Retrieval Results: {index.method.upper()}\n\n")
            f.write(f"**Method:** {index.method}\n")
            f.write(f"**Vocabulary Size:** {index.vocab_size}\n")
            f.write(f"**Number of Queries:** {len(query_set)}\n")
            f.write(f"**Database Size:** {len(index.image_paths)}\n\n")
            f.write("## Metrics\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for key, value in sorted(metrics.items()):
                f.write(f"| {key} | {value:.6f} |\n")
        
        logger.info(f"Summary saved to {md_path}")
    
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Classical Image Retrieval System for Caltech-101"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Build index command
    build_parser = subparsers.add_parser('build_index', help='Build retrieval index')
    build_parser.add_argument('--dataset_dir', type=str, required=True,
                              help='Path to Caltech-101 dataset')
    build_parser.add_argument('--out_dir', type=str, required=True,
                              help='Output directory for index')
    build_parser.add_argument('--method', type=str, required=True,
                              choices=['color', 'bovw', 'tfidf', 'spm'],
                              help='Retrieval method')
    build_parser.add_argument('--k', type=int, default=1000,
                              help='Vocabulary size (for SIFT methods)')
    build_parser.add_argument('--use_rootsift', type=int, default=1,
                              help='Use RootSIFT (1) or SIFT (0)')
    build_parser.add_argument('--max_side', type=int, default=512,
                              help='Max image dimension')
    build_parser.add_argument('--sift_nfeatures', type=int, default=500,
                              help='SIFT nfeatures parameter')
    build_parser.add_argument('--sift_contrast_threshold', type=float, default=0.04,
                              help='SIFT contrast threshold')
    build_parser.add_argument('--sift_edge_threshold', type=int, default=10,
                              help='SIFT edge threshold')
    build_parser.add_argument('--max_images_for_vocab', type=int, default=1000,
                              help='Max images for vocabulary training')
    build_parser.add_argument('--max_descriptors_total', type=int, default=200000,
                              help='Max descriptors for vocabulary')
    build_parser.add_argument('--rebuild_vocab', action='store_true',
                              help='Force rebuild vocabulary')
    build_parser.add_argument('--seed', type=int, default=42,
                              help='Random seed')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query single image')
    query_parser.add_argument('--index_dir', type=str, required=True,
                              help='Index directory')
    query_parser.add_argument('--query_img', type=str, required=True,
                              help='Query image path')
    query_parser.add_argument('--topk', type=int, default=10,
                              help='Number of results')
    query_parser.add_argument('--save_montage', type=int, default=1,
                              help='Save montage visualization')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate retrieval system')
    eval_parser.add_argument('--dataset_dir', type=str, required=True,
                             help='Path to Caltech-101 dataset')
    eval_parser.add_argument('--index_dir', type=str, required=True,
                             help='Index directory')
    eval_parser.add_argument('--queries_per_class', type=int, default=5,
                             help='Queries per class')
    eval_parser.add_argument('--topk', type=int, default=10,
                             help='Top-K for montages')
    eval_parser.add_argument('--save_csv', type=int, default=1,
                             help='Save CSV results')
    eval_parser.add_argument('--save_montages', type=int, default=1,
                             help='Save montage visualizations')
    eval_parser.add_argument('--n_montages', type=int, default=10,
                             help='Number of montages to save')
    eval_parser.add_argument('--seed', type=int, default=42,
                             help='Random seed')
    
    args = parser.parse_args()
    
    if args.command == 'build_index':
        build_index_command(args)
    elif args.command == 'query':
        query_command(args)
    elif args.command == 'evaluate':
        evaluate_command(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
