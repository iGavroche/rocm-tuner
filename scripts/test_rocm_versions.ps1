# WAN i2v Trainer - ROCm Version Testing Script
# Tests both stable and nightly ROCm builds

$ErrorActionPreference = "Continue"

Write-Host "WAN 2.2 i2v 14B LoRA Trainer - ROCm Version Testing" -ForegroundColor Cyan
Write-Host "=" * 60

# Activate virtual environment
if (Test-Path "venv\Scripts\Activate.ps1") {
    & "venv\Scripts\Activate.ps1"
} else {
    Write-Host "ERROR: Virtual environment not found. Run setup_environment.ps1 first." -ForegroundColor Red
    exit 1
}

# Set Python path to include src directory
$env:PYTHONPATH = "$PWD\src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = "$PWD\src"
}

# Check if package can be imported
Write-Host "`nChecking package installation..."
$packageInstalled = $false
try {
    $null = python -c "import trainer" 2>&1
    if ($LASTEXITCODE -eq 0) {
        $packageInstalled = $true
        Write-Host "Package importable" -ForegroundColor Green
    }
} catch {
    $packageInstalled = $false
}

if (-not $packageInstalled) {
    Write-Host "Installing package in editable mode..." -ForegroundColor Yellow
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv pip install -e . 2>&1 | Out-Null
    } else {
        pip install -e . 2>&1 | Out-Null
    }
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Package installed successfully" -ForegroundColor Green
    } else {
        Write-Host "WARNING: Package installation may have failed, continuing with PYTHONPATH..." -ForegroundColor Yellow
    }
}

# Run ROCm compatibility tests
Write-Host "`nRunning ROCm compatibility tests..." -ForegroundColor Cyan
$testScript = Join-Path $PSScriptRoot "test_rocm.py"
if (-not (Test-Path $testScript)) {
    Write-Host "ERROR: test_rocm.py not found" -ForegroundColor Red
    exit 1
}

python $testScript
$testExitCode = $LASTEXITCODE

if ($testExitCode -ne 0) {
    Write-Host "`nWARNING: ROCm tests completed with warnings or errors" -ForegroundColor Yellow
} else {
    Write-Host "`nSUCCESS: ROCm tests passed!" -ForegroundColor Green
}

Write-Host "`nROCm testing complete!" -ForegroundColor Green
Write-Host "Check the output above for recommendations."


