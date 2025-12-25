# Quick Start Guide

## 1. Install Dependencies (5 minutes)

```bash
# Install required packages
pip install -r requirements.txt

# Verify SIFT is available
python -c "import cv2; print('SIFT available:', hasattr(cv2, 'SIFT_create'))"
```

If SIFT is not available:
```bash
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python>=4.8.0
```

## 2. Test with a Single Method (10-15 minutes)

Let's start with the best method (SPM):

```bash
# Build index
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/spm_k1000 \
  --method spm \
  --k 1000 \
  --use_rootsift 1 \
  --seed 42
```

This will:
- Extract SIFT features from all images
- Train a vocabulary of 1000 visual words
- Build SPM features for all images
- Save the index

## 3. Query a Single Image (< 1 second)

```bash
# Query with an airplane image
python main.py query \
  --index_dir output/spm_k1000 \
  --query_img caltech-101/airplane/image_0001.jpg \
  --topk 10 \
  --save_montage 1
```

Check the result montage at: `output/spm_k1000/results/queries/`

## 4. Full Evaluation (5-10 minutes)

```bash
# Evaluate on multiple queries
python main.py evaluate \
  --dataset_dir caltech-101 \
  --index_dir output/spm_k1000 \
  --queries_per_class 5 \
  --topk 10 \
  --save_csv 1 \
  --save_montages 1 \
  --seed 42
```

Results will be saved to:
- `output/spm_k1000/results/metrics_spm_k1000.csv`
- `output/spm_k1000/results/summary_spm_k1000.md`
- `output/spm_k1000/results/montages/` (example query results)

## 5. Compare All Methods (30-40 minutes)

Windows PowerShell:
```powershell
# Color baseline
python main.py build_index --dataset_dir caltech-101 --out_dir output/color --method color --seed 42
python main.py evaluate --dataset_dir caltech-101 --index_dir output/color --queries_per_class 5 --seed 42

# BoVW
python main.py build_index --dataset_dir caltech-101 --out_dir output/bovw_k1000 --method bovw --k 1000 --use_rootsift 1 --seed 42
python main.py evaluate --dataset_dir caltech-101 --index_dir output/bovw_k1000 --queries_per_class 5 --seed 42

# TF-IDF
python main.py build_index --dataset_dir caltech-101 --out_dir output/tfidf_k1000 --method tfidf --k 1000 --use_rootsift 1 --seed 42
python main.py evaluate --dataset_dir caltech-101 --index_dir output/tfidf_k1000 --queries_per_class 5 --seed 42

# SPM
python main.py build_index --dataset_dir caltech-101 --out_dir output/spm_k1000 --method spm --k 1000 --use_rootsift 1 --seed 42
python main.py evaluate --dataset_dir caltech-101 --index_dir output/spm_k1000 --queries_per_class 5 --seed 42
```

## 6. View Results

After evaluation, check:
- **Metrics:** Open CSV files in `output/*/results/metrics_*.csv`
- **Summary:** Read Markdown files in `output/*/results/summary_*.md`
- **Visualizations:** View PNG montages in `output/*/results/montages/`

## Expected Output

You should see metrics like:

```
==================================================
RETRIEVAL METRICS
==================================================
P@1                 : 0.6500
P@5                 : 0.6200
P@10                : 0.5800
mAP                 : 0.6100
avg_extraction_time : 0.0750
avg_query_time      : 0.0020
==================================================
```

## Troubleshooting

**Problem:** Out of memory during vocabulary training
**Solution:** Reduce parameters:
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/spm_k500 \
  --method spm \
  --k 500 \
  --max_images_for_vocab 500 \
  --max_descriptors_total 100000 \
  --seed 42
```

**Problem:** Too slow
**Solution:** Reduce SIFT features:
```bash
python main.py build_index \
  --dataset_dir caltech-101 \
  --out_dir output/spm_k1000_fast \
  --method spm \
  --k 1000 \
  --sift_nfeatures 250 \
  --max_side 256 \
  --seed 42
```

**Problem:** SIFT not available
**Solution:**
```bash
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python
```

## Next Steps

1. Try different vocabulary sizes (K=500, 2000, 4000)
2. Experiment with different query images
3. Analyze which classes perform best/worst
4. Compare timing vs accuracy tradeoffs
5. Read the full README.md for more details
