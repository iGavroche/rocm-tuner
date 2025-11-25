# WAN i2v Trainer - Main Training Script
# Auto-detects ROCm configuration and starts training

param(
    [string]$Config = "configs/wan_i2v_14b.toml"
)

$ErrorActionPreference = "Stop"

Write-Host "WAN 2.2 i2v 14B LoRA Trainer" -ForegroundColor Cyan
Write-Host "=" * 60

# Check for virtual environment (uv uses .venv, traditional venv uses venv)
$venvFound = $false
if (Test-Path ".venv\Scripts\python.exe") {
    # uv-managed virtual environment
    $venvFound = $true
    Write-Host "Found uv virtual environment (.venv)" -ForegroundColor Green
} elseif (Test-Path "venv\Scripts\Activate.ps1") {
    # Traditional virtual environment
    & "venv\Scripts\Activate.ps1"
    $venvFound = $true
    Write-Host "Activated traditional virtual environment (venv)" -ForegroundColor Green
}

if (-not $venvFound) {
    Write-Host "ERROR: Virtual environment not found. Run setup_environment.ps1 first." -ForegroundColor Red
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
$env:ROCM_DEBUG = "0"
$env:HIP_PROFILE = "0"

Write-Host "`nROCm environment configured"
Write-Host "Starting training with config: $Config"

# Set Python path
$env:PYTHONPATH = "$PWD\src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = "$PWD\src"
}

# Determine Python command (use uv run if available, otherwise python)
$useUv = $false
if (Get-Command uv -ErrorAction SilentlyContinue) {
    if (Test-Path ".venv\Scripts\python.exe") {
        $useUv = $true
        Write-Host "Using uv run for Python execution" -ForegroundColor Cyan
    }
}

# Ensure dependencies are installed
Write-Host "`nChecking dependencies..." -ForegroundColor Cyan
$depsInstalled = $true
try {
    if ($useUv) {
        $null = uv run python -c "import toml; import peft; import accelerate" 2>&1 | Out-Null
    } else {
        $null = python -c "import toml; import peft; import accelerate" 2>&1 | Out-Null
    }
    if ($LASTEXITCODE -ne 0) {
        $depsInstalled = $false
    }
} catch {
    $depsInstalled = $false
}

if (-not $depsInstalled) {
    Write-Host "Installing missing dependencies..." -ForegroundColor Yellow
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        # Use uv pip install to install into the active venv
        Write-Host "Using uv to install dependencies from pyproject.toml..." -ForegroundColor Cyan
        uv pip install -e . 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "uv install failed, trying direct dependency install..." -ForegroundColor Yellow
            uv pip install toml peft accelerate transformers safetensors einops opencv-python tqdm pillow numpy
        }
    } else {
        # Fallback: install key dependencies directly
        Write-Host "Installing dependencies with pip..." -ForegroundColor Yellow
        pip install toml peft accelerate transformers safetensors einops opencv-python tqdm pillow numpy
    }
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Dependencies installed successfully" -ForegroundColor Green
    } else {
        Write-Host "WARNING: Some dependencies may not have installed correctly" -ForegroundColor Yellow
        Write-Host "You may need to run: pip install toml peft accelerate transformers safetensors einops opencv-python" -ForegroundColor Yellow
    }
}

# Check if config file exists
if (-not (Test-Path $Config)) {
    Write-Host "ERROR: Configuration file not found: $Config" -ForegroundColor Red
    exit 1
}

# Run training
Write-Host "`nStarting training..." -ForegroundColor Cyan
$trainScript = Join-Path $PSScriptRoot "..\src\trainer\__main__.py"
if (Test-Path $trainScript) {
    if ($useUv) {
        uv run python $trainScript --config $Config
    } else {
        python $trainScript --config $Config
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nERROR: Training failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "ERROR: Training script not found: $trainScript" -ForegroundColor Red
    Write-Host "Make sure the package is properly installed." -ForegroundColor Yellow
    exit 1
}

Write-Host "`nTraining complete!" -ForegroundColor Green


