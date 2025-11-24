# Install AMD ROCm PyTorch build for gfx1151 (Strix Halo)
# This script installs the ROCm-specific PyTorch build from AMD nightlies

Write-Host "Installing AMD ROCm PyTorch build..." -ForegroundColor Cyan
Write-Host "This will install PyTorch with ROCm support for gfx1151 (Strix Halo)" -ForegroundColor Yellow
Write-Host "Using AMD nightlies: https://rocm.nightlies.amd.com/v2/gfx1151/" -ForegroundColor Yellow

# Check if uv is available
if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: uv is not available. Please install uv first." -ForegroundColor Red
    exit 1
}

# Uninstall any existing PyTorch (including broken installations)
Write-Host "`nRemoving any existing PyTorch installations..." -ForegroundColor Yellow
# Force remove even if metadata is broken
uv pip uninstall torch torchvision torchaudio torchsde 2>$null
# Also try to remove the broken dist-info directory if it exists
$brokenTorchPath = "venv\Lib\site-packages\torch-2.10.0a0+rocm7.11.0a20251123.dist-info"
if (Test-Path $brokenTorchPath) {
    Write-Host "Removing broken PyTorch metadata directory..." -ForegroundColor Yellow
    Remove-Item -Path $brokenTorchPath -Recurse -Force -ErrorAction SilentlyContinue
}

# Install AMD ROCm PyTorch from nightlies
# Note: torchsde is not available in AMD nightlies, so we skip it
Write-Host "`nInstalling AMD ROCm PyTorch from nightlies..." -ForegroundColor Cyan
uv pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ --pre torch torchaudio torchvision --upgrade

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nPyTorch with ROCm installed successfully!" -ForegroundColor Green
    Write-Host "`nVerifying installation..." -ForegroundColor Cyan
    uv run python -c "import torch; print('PyTorch:', torch.__version__); print('ROCm available:', torch.cuda.is_available()); print('HIP:', torch.version.hip if hasattr(torch.version, 'hip') else 'N/A')"
} else {
    Write-Host "`nERROR: Failed to install PyTorch with ROCm" -ForegroundColor Red
    Write-Host "Please check:" -ForegroundColor Yellow
    Write-Host "  1. Network connectivity to AMD nightlies" -ForegroundColor Yellow
    Write-Host "  2. The index URL is correct for gfx1151" -ForegroundColor Yellow
    exit 1
}

