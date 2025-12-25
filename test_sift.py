"""
Quick SIFT diagnostic test
"""
import numpy as np
from pathlib import Path
from retrieval.sift import SIFTExtractor
from retrieval.bovw import BoVWVocabulary, BoVWEncoder
from retrieval.tfidf import compute_cosine_similarity

print("=" * 70)
print("SIFT EXTRACTION TEST")
print("=" * 70)

# Create SIFT extractor
extractor = SIFTExtractor(use_rootsift=True, nfeatures=500)
print(f"\n✓ Created SIFT extractor (RootSIFT={extractor.use_rootsift})")

# Test images - same class (faces)
face1 = Path("caltech-101/Faces/image_0001.jpg")
face2 = Path("caltech-101/Faces/image_0002.jpg")
face3 = Path("caltech-101/Faces/image_0010.jpg")

# Different class (airplanes)
plane1 = Path("caltech-101/airplanes/image_0001.jpg")
plane2 = Path("caltech-101/airplanes/image_0002.jpg")

print("\n" + "=" * 70)
print("EXTRACTING FEATURES...")
print("=" * 70)

# Extract features
kp1, desc1, shape1 = extractor.extract(face1)
kp2, desc2, shape2 = extractor.extract(face2)
kp3, desc3, shape3 = extractor.extract(face3)
kp_p1, desc_p1, shape_p1 = extractor.extract(plane1)
kp_p2, desc_p2, shape_p2 = extractor.extract(plane2)

print(f"\n📸 Face 1: {len(desc1)} features, shape {shape1}")
print(f"   Descriptor range: [{desc1.min():.3f}, {desc1.max():.3f}]")
print(f"   Descriptor mean: {desc1.mean():.3f}, std: {desc1.std():.3f}")
print(f"   L2 norm of first feature: {np.linalg.norm(desc1[0]):.3f}")

print(f"\n📸 Face 2: {len(desc2)} features, shape {shape2}")
print(f"   Descriptor range: [{desc2.min():.3f}, {desc2.max():.3f}]")
print(f"   Descriptor mean: {desc2.mean():.3f}, std: {desc2.std():.3f}")
print(f"   L2 norm of first feature: {np.linalg.norm(desc2[0]):.3f}")

print(f"\n📸 Face 3: {len(desc3)} features, shape {shape3}")
print(f"   Descriptor range: [{desc3.min():.3f}, {desc3.max():.3f}]")

print(f"\n✈️  Plane 1: {len(desc_p1)} features, shape {shape_p1}")
print(f"   Descriptor range: [{desc_p1.min():.3f}, {desc_p1.max():.3f}]")

print(f"\n✈️  Plane 2: {len(desc_p2)} features, shape {shape_p2}")
print(f"   Descriptor range: [{desc_p2.min():.3f}, {desc_p2.max():.3f}]")

# Check if RootSIFT normalized (should be unit norm)
if extractor.use_rootsift:
    norms = [np.linalg.norm(desc1[i]) for i in range(min(5, len(desc1)))]
    print(f"\n🔍 RootSIFT normalization check (first 5 features):")
    print(f"   L2 norms: {[f'{n:.4f}' for n in norms]}")
    if all(0.99 < n < 1.01 for n in norms):
        print("   ✅ PASS - Features are L2 normalized (unit norm)")
    else:
        print("   ❌ FAIL - Features are NOT properly normalized!")

# Test BoVW encoding
print("\n" + "=" * 70)
print("TESTING BOVW ENCODING...")
print("=" * 70)

# Create mini vocabulary
print("\n🔨 Training mini vocabulary (K=10) from faces...")
all_descriptors = np.vstack([desc1, desc2, desc3])
print(f"   Total descriptors: {len(all_descriptors)}")

vocab = BoVWVocabulary(n_clusters=10, random_state=42)
vocab.fit(all_descriptors[:200])  # Use subset for speed
print(f"   ✓ Vocabulary trained: {vocab.cluster_centers_.shape}")

# Encode images
encoder = BoVWEncoder(vocab, normalize=True, norm_type='l2')
hist1 = encoder.encode(desc1)
hist2 = encoder.encode(desc2)
hist3 = encoder.encode(desc3)
hist_p1 = encoder.encode(desc_p1)

print(f"\n📊 Face 1 histogram: sum={hist1.sum():.3f}, max={hist1.max():.3f}, non-zero={np.count_nonzero(hist1)}/10")
print(f"📊 Face 2 histogram: sum={hist2.sum():.3f}, max={hist2.max():.3f}, non-zero={np.count_nonzero(hist2)}/10")
print(f"📊 Face 3 histogram: sum={hist3.sum():.3f}, max={hist3.max():.3f}, non-zero={np.count_nonzero(hist3)}/10")
print(f"📊 Plane 1 histogram: sum={hist_p1.sum():.3f}, max={hist_p1.max():.3f}, non-zero={np.count_nonzero(hist_p1)}/10")

if encoder.normalize:
    hist_norm = np.linalg.norm(hist1)
    print(f"\n🔍 Histogram normalization check: L2 norm = {hist_norm:.4f}")
    if 0.99 < hist_norm < 1.01:
        print("   ✅ PASS - Histogram is normalized")
    else:
        print("   ❌ FAIL - Histogram is NOT normalized!")

# Test similarity
print("\n" + "=" * 70)
print("TESTING COSINE SIMILARITY...")
print("=" * 70)

sim_f1_f2 = compute_cosine_similarity(hist1, hist2)
sim_f1_f3 = compute_cosine_similarity(hist1, hist3)
sim_f1_p1 = compute_cosine_similarity(hist1, hist_p1)

# Convert to scalar if needed
if isinstance(sim_f1_f2, np.ndarray):
    sim_f1_f2 = float(sim_f1_f2.flatten()[0])
    sim_f1_f3 = float(sim_f1_f3.flatten()[0])
    sim_f1_p1 = float(sim_f1_p1.flatten()[0])

print(f"\n📏 Similarities:")
print(f"   Face1 ↔ Face2 (same class):  {sim_f1_f2:.4f}")
print(f"   Face1 ↔ Face3 (same class):  {sim_f1_f3:.4f}")
print(f"   Face1 ↔ Plane1 (diff class): {sim_f1_p1:.4f}")

# Check if similarities make sense
if sim_f1_f2 > sim_f1_p1 and sim_f1_f3 > sim_f1_p1:
    print("\n   ✅ PASS - Same-class similarity > different-class similarity")
    print("   🎉 SIFT + BoVW seems to be working correctly!")
else:
    print("\n   ⚠️  WARNING - Same-class similarity is NOT higher!")
    print("   🐛 This suggests a problem with features or encoding")

print("\n" + "=" * 70)
print("TEST COMPLETE")
print("=" * 70)
