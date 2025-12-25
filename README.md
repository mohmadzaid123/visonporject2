# Classical Image Retrieval System for Caltech-101

A complete implementation of classical computer vision techniques for image-to-image retrieval using the Caltech-101 dataset. This project implements SIFT/RootSIFT features with Bag of Visual Words (BoVW), TF-IDF weighting, and Spatial Pyramid Matching (SPM).

## Features

- **Multiple Retrieval Methods:**
  - Baseline: Color histogram (HSV)
  - BoVW: SIFT + Bag of Visual Words
  - TF-IDF: BoVW with TF-IDF weighting
  - SPM: Spatial Pyramid Matching (best performance)

- **Classical CV Only:** No deep learning, uses only SIFT and classical features
- **Reproducible:** Fixed random seeds for consistent results
- **Efficient:** Caching of vocabularies, IDF weights, and features
- **Comprehensive Evaluation:** Precision@K, Recall@K, and mAP metrics
- **Visualization:** Automatic generation of query result montages

## Installation

### Requirements
- Python 3.8+
- OpenCV with SIFT support (opencv-contrib-python)

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

**Important:** This project requires `opencv-contrib-python` for SIFT support. If you have `opencv-python` installed, uninstall it first:

```bash
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python>=4.8.0
```

2. Verify SIFT availability:
```bash
python -c "import cv2; print('SIFT available:', hasattr(cv2, 'SIFT_create'))"
```

## Dataset Setup

Download Caltech-101 dataset and organize it as:
```
caltech-101/
  accordion/
    image_0001.jpg
    image_0002.jpg
    ...
  airplane/
    ...
  ...
```

The dataset folder is already present in your workspace at: `caltech-101/`

## Usage

The system provides three main commands: `build_index`, `query`, and `evaluate`.

### 1. Build Index

Build a retrieval index for a specific method:

**Color Histogram Baseline:**
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/color \
  --method color \
  --seed 42
```

**BoVW (K=1000):**
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/bovw_k1000 \
  --method bovw \
  --k 1000 \
  --use_rootsift 1 \
  --seed 42
```

**TF-IDF (K=1000):**
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/tfidf_k1000 \
  --method tfidf \
  --k 1000 \
  --use_rootsift 1 \
  --seed 42
```

**SPM - Spatial Pyramid Matching (K=1000, Best Method):**
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/spm_k1000 \
  --method spm \
  --k 1000 \
  --use_rootsift 1 \
  --seed 42
```

**SPM with larger vocabulary (K=4000):**
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/spm_k4000 \
  --method spm \
  --k 4000 \
  --use_rootsift 1 \
  --max_images_for_vocab 1500 \
  --max_descriptors_total 300000 \
  --seed 42
```

### 2. Query Single Image

Query the index with a specific image:

```bash
python main.py query \
  --index_dir output/spm_k1000 \
  --query_img caltech-101/airplane/image_0001.jpg \
  --topk 10 \
  --save_montage 1
```

This will:
- Extract features from the query image
- Rank all database images by similarity
- Display top-K results
- Save a montage visualization to `output/spm_k1000/results/queries/`

### 3. Evaluate Retrieval System

Evaluate the system using multiple queries per class:

```bash
python main.py evaluate \
  --dataset_dir caltech-101 \
  --index_dir output/spm_k1000 \
  --queries_per_class 5 \
  --topk 10 \
  --save_csv 1 \
  --save_montages 1 \
  --n_montages 10 \
  --seed 42
```

This will:
- Sample 5 queries from each class
- Run retrieval for all queries
- Compute Precision@K, Recall@K, and mAP
- Save metrics to CSV and Markdown files
- Generate montage visualizations for first 10 queries

## Output Structure

After building an index and running evaluation, the output directory structure:

```
output/
  <method>_k<K>/
    vocab/
      kmeans_k1000.pkl          # Trained vocabulary
    features/
      # (optional cached features)
    index/
      image_list.json           # Database image paths
      labels.json               # Image labels
      vectors.npy               # Feature vectors
      idf.npy                   # IDF weights (for TF-IDF/SPM)
      metadata.json             # Index metadata
    results/
      metrics_<method>_k<K>.csv # Evaluation metrics
      summary_<method>_k<K>.md  # Summary report
      montages/
        query_0001_*.png        # Query result visualizations
      queries/
        # Single query results
```

## Configuration Options

### Build Index Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--method` | - | Method: color, bovw, tfidf, spm |
| `--k` | 1000 | Vocabulary size (BoVW methods) |
| `--use_rootsift` | 1 | Use RootSIFT (1) or SIFT (0) |
| `--max_side` | 512 | Max image dimension |
| `--sift_nfeatures` | 500 | SIFT features per image |
| `--sift_contrast_threshold` | 0.04 | SIFT contrast threshold |
| `--sift_edge_threshold` | 10 | SIFT edge threshold |
| `--max_images_for_vocab` | 1000 | Images for vocabulary training |
| `--max_descriptors_total` | 200000 | Max descriptors for k-means |
| `--seed` | 42 | Random seed |

### Evaluate Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--queries_per_class` | 5 | Queries sampled per class |
| `--topk` | 10 | Top-K for visualization |
| `--save_csv` | 1 | Save metrics to CSV |
| `--save_montages` | 1 | Save query montages |
| `--n_montages` | 10 | Number of montages to save |

## Implementation Details

### Methods

1. **Color Histogram:**
   - HSV color space
   - 32×32×8 bins (H×S×V)
   - L2-normalized histograms
   - Cosine similarity

2. **BoVW (Bag of Visual Words):**
   - SIFT/RootSIFT features
   - K-means clustering (K=1000 or 4000)
   - Hard assignment to visual words
   - L2-normalized histograms
   - Cosine similarity

3. **TF-IDF:**
   - BoVW with TF-IDF weighting
   - IDF: log((N+1)/(df+1)) + 1
   - L2-normalized TF-IDF vectors
   - Cosine similarity (dot product)

4. **SPM (Spatial Pyramid Matching):**
   - Multi-level spatial grids: 1×1, 2×2, 4×4
   - Level weights: 0.25, 0.25, 0.5
   - TF-IDF weighting per cell
   - Final dimension: 21K (K × 21 cells)
   - L2-normalized vectors

### RootSIFT Transformation

RootSIFT improves upon standard SIFT:
1. L1 normalize descriptor
2. Element-wise square root
3. L2 normalize (for cosine similarity)

### Evaluation Metrics

- **Precision@K:** Relevant items in top-K / K
- **Recall@K:** Relevant items in top-K / Total relevant
- **mAP (Mean Average Precision):** Mean of Average Precision over all queries
- **Query Time:** Average time per query (feature extraction + search)

## Troubleshooting

### SIFT Not Available

If you get an error about SIFT not being available:

```bash
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python
```

### Memory Issues

If you run out of memory during vocabulary training:
- Reduce `--max_images_for_vocab` (default: 1000)
- Reduce `--max_descriptors_total` (default: 200000)
- Use a smaller vocabulary size `--k` (try 500)

### Slow Performance

For faster processing:
- Reduce `--sift_nfeatures` (default: 500, try 250)
- Reduce `--max_side` (default: 512, try 256)
- Use smaller vocabulary `--k` (try 500)
- Use BoVW instead of SPM

## Expected Performance

**Realistic ranges** on Caltech-101 (5 queries/class):

| Method | K | mAP | P@1 | P@5 | Query Time |
|--------|---|-----|-----|-----|------------|
| Color | - | 0.25-0.35 | 0.30-0.40 | 0.25-0.35 | ~5ms |
| BoVW | 1000 | 0.35-0.45 | 0.40-0.50 | 0.35-0.45 | ~50ms |
| TF-IDF | 1000 | 0.40-0.52 | 0.45-0.58 | 0.40-0.52 | ~50ms |
| SPM | 1000 | 0.50-0.62 | 0.55-0.68 | 0.50-0.62 | ~80ms |
| SPM | 4000 | 0.55-0.66 | 0.60-0.72 | 0.55-0.66 | ~120ms |

**Note:** Results vary based on:
- Dataset size and image quality
- Query set selection (random sampling affects results)
- Implementation details and hyperparameters
- Number of SIFT features extracted per image

**Why SPM can reach 50-62% mAP:**
- Caltech-101 has centered objects with clean backgrounds (easier than real-world)
- SPM captures spatial layout (objects at consistent locations)
- Original SPM paper (Lazebnik 2006) reported **64% accuracy** on Caltech-101
- Your results may be lower (~40-50%) or higher (~55-62%) depending on settings

## Comparison of Methods

To compare all methods, run evaluations for each:

```bash
# Build indices
for method in color bovw tfidf spm; do
  python main.py build_index \
    --dataset_dir caltech-101 \
    --out_dir output/${method}_k1000 \
    --method $method \
    --k 1000 \
    --use_rootsift 1 \
    --seed 42
done

# Evaluate all
for method in color bovw tfidf spm; do
  python main.py evaluate \
    --dataset_dir caltech-101 \
    --index_dir output/${method}_k1000 \
    --queries_per_class 5 \
    --seed 42
done
```

Then compare the CSV files in `output/*/results/metrics_*.csv`.

## Project Structure

```
vision 2/
├── main.py                    # Main CLI entry point
├── requirements.txt           # Dependencies
├── README.md                  # This file
├── caltech-101/              # Dataset (your existing folder)
├── retrieval/                # Core retrieval modules
│   ├── __init__.py
│   ├── utils.py              # Utilities
│   ├── dataset.py            # Dataset handling
│   ├── preprocess.py         # Image preprocessing
│   ├── sift.py               # SIFT/RootSIFT extraction
│   ├── bovw.py               # Bag of Visual Words
│   ├── tfidf.py              # TF-IDF weighting
│   ├── spm.py                # Spatial Pyramid Matching
│   ├── color_hist.py         # Color histogram baseline
│   ├── index.py              # Indexing and retrieval
│   ├── metrics.py            # Evaluation metrics
│   └── montage.py            # Visualization
└── output/                   # Generated indices and results
```

## References

- Lowe, D. G. (2004). "Distinctive Image Features from Scale-Invariant Keypoints". IJCV.
- Arandjelović, R., & Zisserman, A. (2012). "Three things everyone should know to improve object retrieval". CVPR.
- Lazebnik, S., Schmid, C., & Ponce, J. (2006). "Beyond Bags of Features: Spatial Pyramid Matching". CVPR.

## License

This is an academic project for computer vision coursework (ENCS5343).
#   v i s o n p o r j e c t 2  
 