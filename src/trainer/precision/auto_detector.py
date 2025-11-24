"""
Precision auto-detection for WAN models based on ROCm stability.

Automatically selects safest precision (fp16/fp32) based on model dtype and ROCm compatibility.
"""

import logging
import torch
from typing import Optional, Dict, Tuple
from pathlib import Path
from ..rocm.detector import get_rocm_detector
from ..rocm.detector import get_rocm_detector

logger = logging.getLogger(__name__)


class PrecisionDetector:
    """Auto-detect and select safest precision for training."""
    
    def __init__(self):
        self.rocm_detector = get_rocm_detector()
        self._cached_results: Optional[Dict] = None
    
    def detect_model_dtype(self, model_path: str) -> Optional[torch.dtype]:
        """
        Detect model dtype from checkpoint file.
        
        Args:
            model_path: Path to model checkpoint
        
        Returns:
            Detected dtype (fp16, bf16, fp32) or None
        """
        try:
            from safetensors import safe_open
            
            with safe_open(model_path, framework="pt", device="cpu") as f:
                # Check a few keys to determine dtype
                keys = list(f.keys())
                if not keys:
                    return None
                
                # Get first tensor to check dtype
                sample_key = keys[0]
                sample_tensor = f.get_tensor(sample_key)
                dtype = sample_tensor.dtype
                
                logger.info(f"Detected model dtype: {dtype} from {model_path}")
                return dtype
                
        except Exception as e:
            logger.warning(f"Failed to detect model dtype from {model_path}: {e}")
            # Try to infer from filename
            if "fp16" in model_path.lower():
                return torch.float16
            elif "bf16" in model_path.lower() or "bfloat16" in model_path.lower():
                return torch.bfloat16
            elif "fp32" in model_path.lower() or "float32" in model_path.lower():
                return torch.float32
            
            return None
    
    def test_fp16_stability(self, num_tests: int = 5) -> Tuple[bool, Dict]:
        """
        Test fp16 stability on current ROCm version.
        
        Returns:
            (is_stable, diagnostics): Stability test results
        """
        if not torch.cuda.is_available():
            return False, {"error": "CUDA/ROCm not available"}
        
        device = torch.device("cuda:0")
        diagnostics = {
            "tests_passed": 0,
            "tests_failed": 0,
            "errors": []
        }
        
        # Test 1: Basic fp16 operations
        try:
            a = torch.randn(100, dtype=torch.float16, device=device)
            b = torch.randn(100, dtype=torch.float16, device=device)
            c = a + b
            d = a * b
            
            if torch.isnan(c).any() or torch.isnan(d).any():
                diagnostics["errors"].append("FP16 basic operations produced NaN")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"FP16 basic operations failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 2: FP16 mixed precision operations
        try:
            a_fp32 = torch.randn(100, dtype=torch.float32, device=device)
            b_fp16 = torch.randn(100, dtype=torch.float16, device=device)
            c = a_fp32 * b_fp16  # Mixed precision
            
            if torch.isnan(c).any():
                diagnostics["errors"].append("FP16 mixed precision produced NaN")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"FP16 mixed precision failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 3: FP16 accumulation (common in training)
        try:
            accumulator = torch.zeros(100, dtype=torch.float16, device=device)
            for _ in range(10):
                accumulator += torch.randn(100, dtype=torch.float16, device=device) * 0.1
            
            if torch.isnan(accumulator).any() or torch.isinf(accumulator).any():
                diagnostics["errors"].append("FP16 accumulation produced NaN/Inf")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"FP16 accumulation failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 4: FP16 matrix multiplication (common in models)
        try:
            a = torch.randn(100, 50, dtype=torch.float16, device=device)
            b = torch.randn(50, 100, dtype=torch.float16, device=device)
            c = torch.matmul(a, b)
            
            if torch.isnan(c).any() or torch.isinf(c).any():
                diagnostics["errors"].append("FP16 matrix multiplication produced NaN/Inf")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"FP16 matrix multiplication failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 5: FP16 normalization (common in attention)
        try:
            x = torch.randn(100, dtype=torch.float16, device=device)
            x_norm = torch.nn.functional.normalize(x, p=2, dim=0)
            
            if torch.isnan(x_norm).any() or torch.isinf(x_norm).any():
                diagnostics["errors"].append("FP16 normalization produced NaN/Inf")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"FP16 normalization failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        success = diagnostics["tests_failed"] == 0
        return success, diagnostics
    
    def select_precision(self, model_path: str, user_override: Optional[str] = None) -> Dict:
        """
        Auto-select safest precision for training.
        
        Args:
            model_path: Path to model checkpoint
            user_override: User-specified precision override ("fp16", "fp32", "bf16", "no")
        
        Returns:
            Dictionary with selected precision and reasoning
        """
        result = {
            "model_dtype": None,
            "selected_precision": None,
            "mixed_precision": None,
            "reasoning": [],
            "warnings": [],
        }
        
        # Detect model dtype
        model_dtype = self.detect_model_dtype(model_path)
        result["model_dtype"] = str(model_dtype) if model_dtype else "unknown"
        
        if user_override:
            # User override takes precedence
            result["selected_precision"] = user_override
            result["mixed_precision"] = user_override if user_override != "no" else None
            result["reasoning"].append(f"User override: {user_override}")
            return result
        
        # Get ROCm detection results
        rocm_results = self.rocm_detector.detect_and_test()
        
        # Check if ROCm is available and stable
        if not rocm_results.get("rocm_available", False):
            result["selected_precision"] = "no"
            result["mixed_precision"] = None
            result["reasoning"].append("ROCm not available, using FP32")
            return result
        
        if not rocm_results.get("tensor_tests_passed", False):
            result["selected_precision"] = "no"
            result["mixed_precision"] = None
            result["reasoning"].append("ROCm tensor tests failed, using FP32 for stability")
            return result
        
        # Model dtype determines available options
        if model_dtype == torch.float16:
            # Model is fp16, must use fp16 or fp32
            result["reasoning"].append("Model is FP16, must use FP16 or FP32")
            
            # Test fp16 stability
            is_stable, fp16_diagnostics = self.test_fp16_stability()
            
            if is_stable:
                result["selected_precision"] = "fp16"
                result["mixed_precision"] = "fp16"
                result["reasoning"].append("FP16 stability tests passed")
            else:
                result["selected_precision"] = "no"
                result["mixed_precision"] = None
                result["reasoning"].append("FP16 stability tests failed, using FP32")
                result["warnings"].append(f"FP16 tests failed: {fp16_diagnostics.get('errors', [])}")
        
        elif model_dtype == torch.bfloat16:
            # Model is bf16, must use bf16 or fp32
            result["reasoning"].append("Model is BF16, must use BF16 or FP32")
            
            # BF16 is generally more stable on ROCm than FP16
            result["selected_precision"] = "bf16"
            result["mixed_precision"] = "bf16"
            result["reasoning"].append("BF16 is generally stable on ROCm")
        
        elif model_dtype == torch.float32:
            # Model is fp32, can use any precision
            result["reasoning"].append("Model is FP32, can use any precision")
            
            # Test fp16 stability
            is_stable, fp16_diagnostics = self.test_fp16_stability()
            
            if is_stable:
                result["selected_precision"] = "fp16"
                result["mixed_precision"] = "fp16"
                result["reasoning"].append("FP16 stability tests passed, using FP16 for efficiency")
            else:
                result["selected_precision"] = "no"
                result["mixed_precision"] = None
                result["reasoning"].append("FP16 stability tests failed, using FP32")
        
        else:
            # Unknown dtype, default to fp32
            result["selected_precision"] = "no"
            result["mixed_precision"] = None
            result["reasoning"].append(f"Unknown model dtype ({model_dtype}), using FP32")
        
        return result
    
    def get_precision_config(self, model_path: str, user_override: Optional[str] = None) -> Dict:
        """
        Get complete precision configuration for training.
        
        Returns:
            Dictionary with precision settings and recommendations
        """
        selection = self.select_precision(model_path, user_override)
        
        config = {
            "mixed_precision": selection["mixed_precision"],
            "model_dtype": selection["model_dtype"],
            "selected_precision": selection["selected_precision"],
            "reasoning": selection["reasoning"],
            "warnings": selection["warnings"],
        }
        
        # Add accelerator config
        if selection["mixed_precision"] == "fp16":
            config["accelerator_mixed_precision"] = "fp16"
        elif selection["mixed_precision"] == "bf16":
            config["accelerator_mixed_precision"] = "bf16"
        else:
            config["accelerator_mixed_precision"] = "no"
        
        return config


def get_precision_detector() -> PrecisionDetector:
    """Get singleton precision detector instance."""
    if not hasattr(get_precision_detector, '_instance'):
        get_precision_detector._instance = PrecisionDetector()
    return get_precision_detector._instance


