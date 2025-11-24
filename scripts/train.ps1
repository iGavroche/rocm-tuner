# WAN i2v Trainer - Main Training Script
# Auto-detects ROCm configuration and starts training

param(
    [string]$Config = "configs/wan_i2v_14b.toml",
    [switch]$Quick,
    [switch]$Clean,
    [switch]$Resume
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

# Clean and rebuild cache if requested
if ($Clean) {
    Write-Host "`nCleaning and rebuilding cache..." -ForegroundColor Yellow
    
    # Try to read cache_dir from config file
    $cacheDir = $null
    try {
        # Read config file and extract cache_dir
        $configContent = Get-Content $Config -Raw
        if ($configContent -match 'cache_dir\s*=\s*"([^"]+)"') {
            $cacheDir = $matches[1]
        } elseif ($configContent -match "cache_dir\s*=\s*'([^']+)'") {
            $cacheDir = $matches[1]
        } elseif ($configContent -match 'cache_dir\s*=\s*([^\s\n]+)') {
            $cacheDir = $matches[1].Trim('"', "'")
        }
        
        # Resolve relative paths
        if ($cacheDir -and -not [System.IO.Path]::IsPathRooted($cacheDir)) {
            $cacheDir = Join-Path $PWD $cacheDir
        }
    } catch {
        Write-Host "WARNING: Could not parse config file for cache_dir: $_" -ForegroundColor Yellow
    }
    
    # Default cache directory if not found in config
    if (-not $cacheDir) {
        $cacheDir = "./cache"
    }
    
    # Remove cache directory if it exists
    if (Test-Path $cacheDir) {
        Write-Host "  Removing cache directory: $cacheDir" -ForegroundColor Yellow
        try {
            Remove-Item -Recurse -Force $cacheDir
            Write-Host "  Cache directory removed successfully" -ForegroundColor Green
        } catch {
            Write-Host "  WARNING: Failed to remove cache directory: $_" -ForegroundColor Yellow
            Write-Host "  You may need to manually delete: $cacheDir" -ForegroundColor Yellow
        }
    } else {
        Write-Host "  Cache directory does not exist: $cacheDir" -ForegroundColor Cyan
    }
    
    # Rebuild cache using cache_latents.ps1
    Write-Host "`nRebuilding cache..." -ForegroundColor Cyan
    $cacheScript = Join-Path $PSScriptRoot "cache_latents.ps1"
    if (Test-Path $cacheScript) {
        Write-Host "  Running cache_latents.ps1..." -ForegroundColor Cyan
        & $cacheScript -Config $Config -CacheDir $cacheDir
        if ($LASTEXITCODE -ne 0) {
            Write-Host "`nWARNING: Cache rebuilding failed with exit code $LASTEXITCODE" -ForegroundColor Yellow
            Write-Host "Training will continue, but cache will be built on-the-fly (slower)" -ForegroundColor Yellow
            Write-Host "You can manually rebuild cache later with: .\scripts\cache_latents.ps1 -Config $Config -CacheDir $cacheDir" -ForegroundColor Yellow
        } else {
            Write-Host "  Cache rebuilt successfully!" -ForegroundColor Green
        }
    } else {
        Write-Host "  WARNING: cache_latents.ps1 not found at $cacheScript" -ForegroundColor Yellow
        Write-Host "  Cache will be built on-the-fly during training (slower)" -ForegroundColor Yellow
    }
}

# Run training
Write-Host "`nStarting training..." -ForegroundColor Cyan
if ($Quick) {
    Write-Host "Quick mode enabled: training on 10 images for 100 steps" -ForegroundColor Yellow
}
$trainScript = Join-Path $PSScriptRoot "..\src\trainer\__main__.py"
if (Test-Path $trainScript) {
    $trainArgs = @("--config", $Config)
    if ($Quick) {
        $trainArgs += "--quick"
    }
    if ($Resume) {
        $trainArgs += "--resume"
        Write-Host "Resume mode enabled: will load latest checkpoint" -ForegroundColor Yellow
    }
    if ($useUv) {
        uv run python $trainScript $trainArgs
    } else {
        python $trainScript $trainArgs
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


