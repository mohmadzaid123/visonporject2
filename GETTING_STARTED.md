# 🚀 Getting Started - Complete Guide

## Step 1: Install Dependencies

Open PowerShell in the project directory and run:

```powershell
# Install required packages
pip install -r requirements.txt
```

**Important:** You need `opencv-contrib-python` (not `opencv-python`) for SIFT support:

```powershell
# If you have issues with OpenCV SIFT
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python>=4.8.0
```

## Step 2: Verify Installation

Test that everything is working:

```powershell
python test_installation.py
```

You should see:
```
✓ numpy X.XX.X
✓ opencv X.XX.X
✓ scikit-learn X.XX.X
✓ tqdm X.XX.X
✓ SIFT is available!
✓ All modules loaded
✓ Dataset found with 101 classes
✓ Successfully loaded XXXX images

✓ All tests passed! System is ready to use.
```

## Step 3: Run Your First Experiment

Let's start with the **SPM method** (best performance):

### A) Build the Index (5-10 minutes)

```powershell
python main.py build_index `
  --dataset_dir caltech-101 `
  --out_dir output/spm_k1000 `
  --method spm `
  --k 1000 `
  --use_rootsift 1 `
  --seed 42
```

This will:
- Extract SIFT features from all images (~9000 images)
- Train a vocabulary of 1000 visual words
- Build SPM features (21,000 dimensions per image)
- Save everything to `output/spm_k1000/`

### B) Query a Single Image (< 1 second)

```powershell
python main.py query `
  --index_dir output/spm_k1000 `
  --query_img caltech-101/airplanes/image_0001.jpg `
  --topk 10 `
  --save_montage 1
```

This will:
- Extract features from your query image
- Find the 10 most similar images
- Display results in console
- Save a visualization to `output/spm_k1000/results/queries/`

### C) Full Evaluation (5-10 minutes)

```powershell
python main.py evaluate `
  --dataset_dir caltech-101 `
  --index_dir output/spm_k1000 `
  --queries_per_class 5 `
  --topk 10 `
  --save_csv 1 `
  --save_montages 1 `
  --seed 42
```

This will:
- Sample 5 queries from each class (~500 total queries)
- Run retrieval for each query
- Compute Precision@K and mAP
- Save metrics to CSV and Markdown
- Generate 10 example montages

**Expected Output (ranges):**
```
==================================================
RETRIEVAL METRICS
==================================================
P@1                 : 0.55 - 0.68  (55-68%)
P@5                 : 0.50 - 0.62  (50-62%)
P@10                : 0.48 - 0.60  (48-60%)
mAP                 : 0.50 - 0.62  (50-62%)
avg_extraction_time : 0.0750
avg_query_time      : 0.0020
==================================================

Note: Your results may vary! Factors affecting performance:
- Query set randomness (different queries = different scores)
- SIFT parameters (more features = better but slower)
- Vocabulary size (K=4000 better than K=1000)
- Dataset completeness (some images may be corrupted)

Typical results: mAP between 0.45-0.58 for most runs

Results saved to:
  output/spm_k1000/results/metrics_spm_k1000.csv
  output/spm_k1000/results/summary_spm_k1000.md
  output/spm_k1000/results/montages/
```

## Step 4: Compare All Methods

Run the automated experiment script:

```powershell
.\run_experiments.ps1
```

This will build indices and evaluate all methods:
1. Color Histogram (baseline)
2. BoVW (K=1000)
3. TF-IDF (K=1000)
4. SPM (K=1000) - Best
5. SPM (K=4000) - Even better (if you have time)

**Total time:** ~30-40 minutes for all methods

### View Comparison

```powershell
python compare_results.py --output_dir output --save comparison.txt
```

This generates:
- `comparison.txt` - Text table
- `comparison.csv` - CSV for analysis
- `comparison.md` - Markdown table

## Step 5: View Results

### Metrics (Quantitative)
- Open `output/*/results/metrics_*.csv` in Excel
- Read `output/*/results/summary_*.md` 
- Check `comparison.csv` for side-by-side comparison

### Visualizations (Qualitative)
- Browse `output/*/results/montages/*.png`
- See query image + top 10 results
- Check if retrieved images are from same class

### Example Interpretation

If you see:
```
P@1  = 0.65  → 65% of queries: top result is correct class
P@5  = 0.60  → 60% of top-5 results are correct class
P@10 = 0.55  → 55% of top-10 results are correct class
mAP  = 0.61  → Overall retrieval quality
```

## Quick Commands Reference

### Build Index
```powershell
# Color baseline (fast)
python main.py build_index --dataset_dir caltech-101 --out_dir output/color --method color

# BoVW
python main.py build_index --dataset_dir caltech-101 --out_dir output/bovw_k1000 --method bovw --k 1000 --use_rootsift 1

# TF-IDF
python main.py build_index --dataset_dir caltech-101 --out_dir output/tfidf_k1000 --method tfidf --k 1000 --use_rootsift 1

# SPM (best)
python main.py build_index --dataset_dir caltech-101 --out_dir output/spm_k1000 --method spm --k 1000 --use_rootsift 1
```

### Query
```powershell
python main.py query --index_dir output/spm_k1000 --query_img caltech-101/airplane/image_0001.jpg --topk 10
```

### Evaluate
```powershell
python main.py evaluate --dataset_dir caltech-101 --index_dir output/spm_k1000 --queries_per_class 5
```

## Troubleshooting

### Problem: "SIFT is not available"
**Solution:**
```powershell
pip uninstall opencv-python opencv-contrib-python -y
pip install opencv-contrib-python
python -c "import cv2; print('SIFT available:', hasattr(cv2, 'SIFT_create'))"
```

### Problem: Out of Memory
**Solution:** Use smaller parameters
```powershell
python main.py build_index `
  --dataset_dir caltech-101 `
  --out_dir output/spm_k500_small `
  --method spm `
  --k 500 `
  --max_images_for_vocab 500 `
  --max_descriptors_total 100000 `
  --sift_nfeatures 250
```

### Problem: Too Slow
**Solution:** Use faster settings
```powershell
python main.py build_index `
  --dataset_dir caltech-101 `
  --out_dir output/bovw_fast `
  --method bovw `
  --k 500 `
  --sift_nfeatures 250 `
  --max_side 256
```

### Problem: Import Errors
**Solution:**
```powershell
# Make sure you're in the project directory
cd "c:\Users\zaid\OneDrive\Desktop\vision 2"

# Reinstall packages
pip install -r requirements.txt
```

## Understanding the Methods

### 1. Color Histogram (Baseline)
- **What:** HSV color distribution
- **Fast:** ✓ (~5ms per query)
- **Accurate:** Low (~30% mAP)
- **Use for:** Quick baseline comparison

### 2. BoVW (Bag of Visual Words)
- **What:** SIFT features quantized to visual words
- **Fast:** ✓ (~50ms per query)
- **Accurate:** Medium (~45% mAP)
- **Use for:** Standard baseline

### 3. TF-IDF
- **What:** BoVW with TF-IDF weighting
- **Fast:** ✓ (~50ms per query)
- **Accurate:** Good (~50% mAP)
- **Use for:** Weighted importance

### 4. SPM (Spatial Pyramid Matching) ⭐
- **What:** Multi-scale spatial grids with TF-IDF
- **Fast:** Medium (~80ms per query)
- **Accurate:** Best (50-62% mAP, can reach 60%+ with tuning)
- **Use for:** Best performance
- **Note:** Classic method from 2006, still competitive on Caltech-101!

## Next Steps

1. ✅ Install dependencies
2. ✅ Test installation
3. ✅ Run SPM experiment
4. ✅ Query some images
5. ✅ Evaluate system
6. ✅ Compare all methods
7. 📊 Analyze results
8. 📝 Write report using metrics + montages

## Files You'll Need for Report

- `comparison.csv` - Performance comparison table
- `output/*/results/metrics_*.csv` - Detailed metrics per method
- `output/*/results/summary_*.md` - Summary reports
- `output/*/results/montages/*.png` - Visual examples
- Code in `retrieval/` modules - For methodology section

## Help

For more details, see:
- **README.md** - Complete documentation
- **QUICKSTART.md** - Fast setup guide  
- **PROJECT_SUMMARY.md** - Technical overview
- **CHECKLIST.md** - Implementation verification

Or run:
```powershell
python main.py --help
python main.py build_index --help
python main.py query --help
python main.py evaluate --help
```

---

**🎓 Academic Project**
Course: ENCS5343 Computer Vision
Institution: Birzeit University
Project: Image-to-Image Retrieval using Classical CV
