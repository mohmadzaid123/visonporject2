"""
Test script to verify installation and basic functionality
"""
import sys

def test_imports():
    """Test that all required packages are installed"""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ numpy", np.__version__)
    except ImportError as e:
        print("✗ numpy not found")
        return False
    
    try:
        import cv2
        print("✓ opencv", cv2.__version__)
    except ImportError as e:
        print("✗ opencv not found")
        return False
    
    try:
        from sklearn.cluster import KMeans
        import sklearn
        print("✓ scikit-learn", sklearn.__version__)
    except ImportError as e:
        print("✗ scikit-learn not found")
        return False
    
    try:
        import tqdm
        print("✓ tqdm", tqdm.__version__)
    except ImportError as e:
        print("✗ tqdm not found")
        return False
    
    return True


def test_sift():
    """Test SIFT availability"""
    print("\nTesting SIFT availability...")
    
    try:
        import cv2
        sift = cv2.SIFT_create()
        print("✓ SIFT is available!")
        return True
    except AttributeError:
        print("✗ SIFT not available")
        print("\nTo fix this, run:")
        print("  pip uninstall opencv-python opencv-contrib-python -y")
        print("  pip install opencv-contrib-python>=4.8.0")
        return False
    except Exception as e:
        print(f"✗ Error testing SIFT: {e}")
        return False


def test_modules():
    """Test that custom modules can be imported"""
    print("\nTesting custom modules...")
    
    modules = [
        'retrieval.utils',
        'retrieval.dataset',
        'retrieval.preprocess',
        'retrieval.sift',
        'retrieval.bovw',
        'retrieval.tfidf',
        'retrieval.spm',
        'retrieval.color_hist',
        'retrieval.index',
        'retrieval.metrics',
        'retrieval.montage'
    ]
    
    all_ok = True
    for module_name in modules:
        try:
            __import__(module_name)
            print(f"✓ {module_name}")
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
            all_ok = False
    
    return all_ok


def test_dataset():
    """Test dataset loading"""
    print("\nTesting dataset...")
    
    from pathlib import Path
    
    dataset_dir = Path("caltech-101")
    
    if not dataset_dir.exists():
        print(f"✗ Dataset directory not found: {dataset_dir}")
        print("  Please ensure the Caltech-101 dataset is present.")
        return False
    
    # Count classes
    classes = [d for d in dataset_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    print(f"✓ Dataset found with {len(classes)} classes")
    
    # Test loading with our dataset class
    try:
        from retrieval.dataset import Caltech101Dataset
        dataset = Caltech101Dataset(str(dataset_dir))
        print(f"✓ Successfully loaded {len(dataset.images)} images")
        return True
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return False


def main():
    print("=" * 60)
    print("Image Retrieval System - Installation Test")
    print("=" * 60)
    print()
    
    results = []
    
    # Run tests
    results.append(("Package Imports", test_imports()))
    results.append(("SIFT Availability", test_sift()))
    results.append(("Custom Modules", test_modules()))
    results.append(("Dataset Loading", test_dataset()))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "PASSED" if passed else "FAILED"
        symbol = "✓" if passed else "✗"
        print(f"{symbol} {test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("\n✓ All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("  1. Read QUICKSTART.md for usage examples")
        print("  2. Run: python main.py build_index --help")
        return 0
    else:
        print("\n✗ Some tests failed. Please fix the issues above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
