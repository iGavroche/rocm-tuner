# WAN 2.2 i2v - Cache Latents and Encodings Script
# Pre-caches VAE latents, T5 embeddings, and CLIP features for faster training

param(
    [string]$Config = "configs/wan_i2v_14b.toml",
    [string]$CacheDir = "./cache"
)

$ErrorActionPreference = "Stop"

Write-Host "WAN 2.2 i2v - Cache Latents and Encodings" -ForegroundColor Cyan
Write-Host "=" * 60

# Check if uv is available (uv manages the environment)
if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: uv is not available. Please install uv first." -ForegroundColor Red
    Write-Host "Install with: pip install uv" -ForegroundColor Yellow
    exit 1
}

# Set ROCm environment variables
$env:PYTHONIOENCODING = "utf-8"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:HIP_DISABLE_IPC = "1"
$env:HSA_OVERRIDE_GFX_VERSION = "11.5.1"  # For gfx1151 (Strix Halo)
$env:HIP_LAUNCH_BLOCKING = "0"
$env:AMD_LOG_LEVEL = "1"
$env:HIP_VISIBLE_DEVICES = "0"

# Set Python path (standalone - no parent project needed)
$env:PYTHONPATH = "$PWD\src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = "$PWD\src"
}

Write-Host "`nROCm environment configured"
Write-Host "Cache directory: $CacheDir"
Write-Host "Config: $Config"

# Create cache directory
if (-not (Test-Path $CacheDir)) {
    New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null
    Write-Host "Created cache directory: $CacheDir" -ForegroundColor Green
}

# Check if config file exists
if (-not (Test-Path $Config)) {
    Write-Host "ERROR: Configuration file not found: $Config" -ForegroundColor Red
    exit 1
}

# Run caching script using the .venv Python directly
Write-Host "`nStarting caching process..." -ForegroundColor Cyan
$cacheScript = Join-Path $PSScriptRoot "..\src\trainer\cache_latents.py"
$pythonExe = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    Write-Host "ERROR: Python executable not found at $pythonExe" -ForegroundColor Red
    Write-Host "Please run: uv sync" -ForegroundColor Yellow
    exit 1
}

if (Test-Path $cacheScript) {
    # Set PYTHONPATH to include src directory
    $env:PYTHONPATH = "$PWD\src"
    # Run the script directly with .venv Python
    & $pythonExe $cacheScript --config $Config --cache_dir $CacheDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nERROR: Caching failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "ERROR: Caching script not found: $cacheScript" -ForegroundColor Red
    exit 1
}

Write-Host "`nCaching complete!" -ForegroundColor Green
Write-Host "Cache directory: $CacheDir" -ForegroundColor Cyan
Write-Host "You can now run training with: .\scripts\train.ps1 -Config $Config" -ForegroundColor Green

