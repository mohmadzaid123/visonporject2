# Run all experiments and generate comparison
# This script will build indices and evaluate all methods

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Image Retrieval System - Full Evaluation" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$DATASET_DIR = "caltech-101"
$SEED = 42
$QUERIES_PER_CLASS = 5

# Check if dataset exists
if (-not (Test-Path $DATASET_DIR)) {
    Write-Host "ERROR: Dataset directory not found: $DATASET_DIR" -ForegroundColor Red
    Write-Host "Please ensure the Caltech-101 dataset is in the current directory." -ForegroundColor Red
    exit 1
}

Write-Host "Dataset found: $DATASET_DIR" -ForegroundColor Green
Write-Host ""

# Function to run build and evaluate
function Run-Experiment {
    param(
        [string]$Name,
        [string]$Method,
        [int]$K = 1000,
        [int]$UseRootSIFT = 1
    )
    
    $OutDir = "output/${Method}_k${K}"
    
    Write-Host "========================================" -ForegroundColor Yellow
    Write-Host "Experiment: $Name" -ForegroundColor Yellow
    Write-Host "Method: $Method, K: $K" -ForegroundColor Yellow
    Write-Host "========================================" -ForegroundColor Yellow
    
    # Build index
    Write-Host "Building index..." -ForegroundColor Cyan
    if ($Method -eq "color") {
        python main.py build_index `
            --dataset_dir $DATASET_DIR `
            --out_dir $OutDir `
            --method $Method `
            --seed $SEED
    } else {
        python main.py build_index `
            --dataset_dir $DATASET_DIR `
            --out_dir $OutDir `
            --method $Method `
            --k $K `
            --use_rootsift $UseRootSIFT `
            --seed $SEED
    }
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to build index for $Name" -ForegroundColor Red
        return $false
    }
    
    Write-Host "Index built successfully!" -ForegroundColor Green
    Write-Host ""
    
    # Evaluate
    Write-Host "Evaluating..." -ForegroundColor Cyan
    python main.py evaluate `
        --dataset_dir $DATASET_DIR `
        --index_dir $OutDir `
        --queries_per_class $QUERIES_PER_CLASS `
        --save_csv 1 `
        --save_montages 1 `
        --seed $SEED
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to evaluate $Name" -ForegroundColor Red
        return $false
    }
    
    Write-Host "Evaluation complete!" -ForegroundColor Green
    Write-Host ""
    
    return $true
}

# Run experiments
$experiments = @(
    @{Name="Color Histogram Baseline"; Method="color"; K=0; UseRootSIFT=0},
    @{Name="BoVW (K=1000)"; Method="bovw"; K=1000; UseRootSIFT=1},
    @{Name="TF-IDF (K=1000)"; Method="tfidf"; K=1000; UseRootSIFT=1},
    @{Name="SPM (K=1000)"; Method="spm"; K=1000; UseRootSIFT=1},
    @{Name="SPM (K=4000)"; Method="spm"; K=4000; UseRootSIFT=1}
)

$results = @()

foreach ($exp in $experiments) {
    $success = Run-Experiment -Name $exp.Name -Method $exp.Method -K $exp.K -UseRootSIFT $exp.UseRootSIFT
    
    if ($success) {
        $results += @{
            Name = $exp.Name
            Method = $exp.Method
            K = $exp.K
            Success = $true
        }
    } else {
        $results += @{
            Name = $exp.Name
            Method = $exp.Method
            K = $exp.K
            Success = $false
        }
    }
}

# Summary
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "EXPERIMENT SUMMARY" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

foreach ($result in $results) {
    $status = if ($result.Success) { "SUCCESS" } else { "FAILED" }
    $color = if ($result.Success) { "Green" } else { "Red" }
    Write-Host "$($result.Name): $status" -ForegroundColor $color
}

Write-Host ""
Write-Host "Results saved to:" -ForegroundColor Cyan
Write-Host "  output/*/results/metrics_*.csv" -ForegroundColor White
Write-Host "  output/*/results/summary_*.md" -ForegroundColor White
Write-Host "  output/*/results/montages/" -ForegroundColor White
Write-Host ""
Write-Host "To view a comparison, check the CSV files in each results directory." -ForegroundColor Yellow
