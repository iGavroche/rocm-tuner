# Setup environment for WAN i2v Trainer
# Installs AMD ROCm PyTorch first, then other dependencies

Write-Host "Setting up WAN i2v Trainer environment..." -ForegroundColor Cyan

# Check if uv is available
if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: uv is not available. Please install uv first." -ForegroundColor Red
    Write-Host "Install with: pip install uv" -ForegroundColor Yellow
    exit 1
}

# First, clean up any broken PyTorch installations
Write-Host "`nCleaning up any existing PyTorch installations..." -ForegroundColor Yellow
uv pip uninstall torch torchvision torchaudio torchsde 2>$null

# Install AMD ROCm PyTorch FIRST (before other dependencies)
Write-Host "`nInstalling AMD ROCm PyTorch (must be installed first)..." -ForegroundColor Cyan
& "$PSScriptRoot\install_rocm_torch.ps1"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install PyTorch with ROCm" -ForegroundColor Red
    Write-Host "Please install PyTorch manually first, then run this script again" -ForegroundColor Yellow
    exit 1
}

# Install other dependencies from requirements.txt (excluding torch packages)
Write-Host "`nInstalling other dependencies from requirements.txt..." -ForegroundColor Cyan
uv pip install -r requirements.txt --no-deps torch torchvision torchaudio torchsde

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nEnvironment setup complete!" -ForegroundColor Green
} else {
    Write-Host "`nWARNING: Some dependencies may have failed to install" -ForegroundColor Yellow
    exit 1
}
