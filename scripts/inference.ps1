# Inference script to test LoRA effectiveness
# Generates samples with and without LoRA to compare results

param(
    [string]$Config = "configs/wan_i2v_14b.toml",
    [string]$LoraPath = "output/wan_i2v_14b_lora.safetensors",
    [string]$Prompt = "a beautiful landscape",
    [string]$ImagePath = "",
    [int]$NumSteps = 50,
    [string]$OutputDir = "output/samples"
)

Write-Host "ROCm Tuner - LoRA Inference Test" -ForegroundColor Cyan
Write-Host "=================================" -ForegroundColor Cyan

# Check if uv is available
$useUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)

if ($useUv) {
    Write-Host "Using uv for package management" -ForegroundColor Green
} else {
    Write-Host "uv not found, using system Python" -ForegroundColor Yellow
}

# Run inference script
$inferenceScript = Join-Path $PSScriptRoot "..\src\trainer\inference.py"
if (Test-Path $inferenceScript) {
    $inferenceArgs = @("--config", $Config, "--lora", $LoraPath, "--prompt", $Prompt, "--steps", $NumSteps, "--output-dir", $OutputDir)
    if ($ImagePath) {
        $inferenceArgs += "--image"
        $inferenceArgs += $ImagePath
    }
    
    if ($useUv) {
        uv run python $inferenceScript $inferenceArgs
    } else {
        python $inferenceScript $inferenceArgs
    }
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nERROR: Inference failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "ERROR: Inference script not found: $inferenceScript" -ForegroundColor Red
    exit 1
}

Write-Host "`nInference complete! Check $OutputDir for results." -ForegroundColor Green

