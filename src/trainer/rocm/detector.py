"""
ROCm version detection and compatibility testing.

This module detects installed ROCm versions (stable vs nightly), tests functionality,
and identifies known buggy versions (e.g., GitHub issue #3874).
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch

logger = logging.getLogger(__name__)

# Known buggy ROCm versions (GitHub issue #3874: tensor transfer corruption)
KNOWN_BUGGY_VERSIONS = [
    "6.4.4",  # Known to have tensor transfer corruption on Windows
]

# Cache file for detection results
CACHE_FILE = Path.home() / ".wan_trainer_rocm_cache.json"


class ROCmDetector:
    """Detect and test ROCm installation."""
    
    def __init__(self):
        self.cache_file = CACHE_FILE
        self.cached_results: Optional[Dict] = None
        self._load_cache()
    
    def _load_cache(self):
        """Load cached detection results."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r') as f:
                    self.cached_results = json.load(f)
                logger.info(f"Loaded cached ROCm detection results from {self.cache_file}")
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
                self.cached_results = None
    
    def _save_cache(self, results: Dict):
        """Save detection results to cache."""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Cached ROCm detection results to {self.cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def detect_rocm_version(self) -> Optional[str]:
        """Detect installed ROCm version from PyTorch."""
        if not torch.cuda.is_available():
            logger.warning("CUDA/ROCm not available")
            return None
        
        if hasattr(torch.version, 'hip') and torch.version.hip:
            version = torch.version.hip
            logger.info(f"Detected ROCm version: {version}")
            return version
        
        logger.warning("ROCm version not detected (may still be ROCm)")
        return None
    
    def is_nightly_build(self, version: Optional[str] = None) -> bool:
        """Check if ROCm version is a nightly build."""
        if version is None:
            version = self.detect_rocm_version()
        
        if version is None:
            return False
        
        # Nightly builds typically have 'dev' or date-like patterns
        # Stable builds are typically like "5.7.0", "6.1.0", etc.
        is_nightly = (
            'dev' in version.lower() or
            'nightly' in version.lower() or
            '+' in version or  # e.g., "2.10.0a0+rocm7.10.0a"
            'a' in version.lower()  # e.g., "7.10.0a"
        )
        
        return is_nightly
    
    def is_known_buggy(self, version: Optional[str] = None) -> bool:
        """Check if ROCm version is known to be buggy."""
        if version is None:
            version = self.detect_rocm_version()
        
        if version is None:
            return False
        
        # Check against known buggy versions
        for buggy_version in KNOWN_BUGGY_VERSIONS:
            if buggy_version in version:
                logger.warning(f"Known buggy ROCm version detected: {version}")
                return True
        
        return False
    
    def test_tensor_operations(self, num_tests: int = 5) -> Tuple[bool, Dict]:
        """
        Test basic tensor operations to verify ROCm functionality.
        
        Returns:
            (success, diagnostics): Success status and diagnostic information
        """
        if not torch.cuda.is_available():
            return False, {"error": "CUDA/ROCm not available"}
        
        device = torch.device("cuda:0")
        diagnostics = {
            "tests_passed": 0,
            "tests_failed": 0,
            "errors": []
        }
        
        # Test 1: Simple tensor creation on GPU
        try:
            x = torch.randn(100, device=device)
            if torch.isnan(x).any() or (x == 0).all():
                diagnostics["errors"].append("Tensor creation produced NaN or all zeros")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"Tensor creation failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 2: CPU to GPU transfer
        try:
            cpu_tensor = torch.randn(100)
            gpu_tensor = cpu_tensor.to(device)
            if torch.isnan(gpu_tensor).any() or (gpu_tensor == 0).all():
                diagnostics["errors"].append("CPU→GPU transfer produced NaN or all zeros")
                diagnostics["tests_failed"] += 1
            elif not torch.allclose(cpu_tensor, gpu_tensor.cpu(), atol=1e-5):
                diagnostics["errors"].append("CPU→GPU transfer corrupted values")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"CPU→GPU transfer failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 3: GPU operations (add, multiply)
        try:
            a = torch.randn(100, device=device)
            b = torch.randn(100, device=device)
            c = a + b
            d = a * b
            if torch.isnan(c).any() or torch.isnan(d).any():
                diagnostics["errors"].append("GPU operations produced NaN")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"GPU operations failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 4: Multiple transfers (test for corruption)
        try:
            success_count = 0
            for i in range(num_tests):
                cpu_tensor = torch.randn(100)
                gpu_tensor = cpu_tensor.to(device)
                if not torch.isnan(gpu_tensor).any() and not (gpu_tensor == 0).all():
                    if torch.allclose(cpu_tensor, gpu_tensor.cpu(), atol=1e-5):
                        success_count += 1
            
            if success_count == num_tests:
                diagnostics["tests_passed"] += 1
            else:
                diagnostics["errors"].append(f"Only {success_count}/{num_tests} transfers succeeded")
                diagnostics["tests_failed"] += 1
        except Exception as e:
            diagnostics["errors"].append(f"Multiple transfers test failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        # Test 5: Memory allocation
        try:
            large_tensor = torch.randn(1000, 1000, device=device)
            if torch.isnan(large_tensor).any() or (large_tensor == 0).all():
                diagnostics["errors"].append("Large tensor allocation produced NaN or zeros")
                diagnostics["tests_failed"] += 1
            else:
                diagnostics["tests_passed"] += 1
            del large_tensor
            torch.cuda.empty_cache()
        except Exception as e:
            diagnostics["errors"].append(f"Memory allocation failed: {e}")
            diagnostics["tests_failed"] += 1
            return False, diagnostics
        
        success = diagnostics["tests_failed"] == 0
        return success, diagnostics
    
    def detect_and_test(self, use_cache: bool = True) -> Dict:
        """
        Comprehensive ROCm detection and testing.
        
        Returns:
            Dictionary with detection results, test results, and recommendations
        """
        # Check cache first
        if use_cache and self.cached_results:
            logger.info("Using cached ROCm detection results")
            return self.cached_results
        
        results = {
            "rocm_available": torch.cuda.is_available(),
            "rocm_version": None,
            "is_nightly": False,
            "is_known_buggy": False,
            "tensor_tests_passed": False,
            "tensor_test_diagnostics": {},
            "recommendation": "unknown",
            "device_name": None,
            "pytorch_version": torch.__version__,
        }
        
        if not results["rocm_available"]:
            results["recommendation"] = "rocm_not_available"
            return results
        
        # Get device info
        try:
            results["device_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        
        # Detect version
        version = self.detect_rocm_version()
        results["rocm_version"] = version
        results["is_nightly"] = self.is_nightly_build(version)
        results["is_known_buggy"] = self.is_known_buggy(version)
        
        # Test tensor operations
        logger.info("Testing ROCm tensor operations...")
        test_success, test_diagnostics = self.test_tensor_operations()
        results["tensor_tests_passed"] = test_success
        results["tensor_test_diagnostics"] = test_diagnostics
        
        # Generate recommendation
        if not test_success:
            results["recommendation"] = "unstable"
        elif results["is_known_buggy"]:
            results["recommendation"] = "buggy_but_usable"
        elif results["is_nightly"]:
            results["recommendation"] = "nightly_stable"
        else:
            results["recommendation"] = "stable"
        
        # Cache results
        self._save_cache(results)
        
        return results
    
    def get_best_configuration(self) -> Dict:
        """
        Get best ROCm configuration based on detection results.
        
        Returns:
            Dictionary with recommended environment variables and settings
        """
        results = self.detect_and_test()
        
        config = {
            "HIP_DISABLE_IPC": "1",  # Required for Windows multiprocessing
            "HIP_LAUNCH_BLOCKING": "0",  # Performance (set to "1" for debugging)
            "AMD_LOG_LEVEL": "1",  # Error level logging
            "HIP_VISIBLE_DEVICES": "0",
            "ROCM_DEBUG": "0",
            "HIP_PROFILE": "0",
        }
        
        # Add GPU architecture override for gfx1151 (Strix Halo)
        if results.get("device_name") and "gfx1151" in results.get("device_name", "").lower():
            config["HSA_OVERRIDE_GFX_VERSION"] = "11.5.1"
        
        # If tensor tests failed, enable more conservative settings
        if not results.get("tensor_tests_passed", False):
            config["HIP_LAUNCH_BLOCKING"] = "1"  # More stable but slower
            config["AMD_LOG_LEVEL"] = "2"  # More verbose logging
        
        # If known buggy version, add workarounds
        if results.get("is_known_buggy", False):
            config["HIP_LAUNCH_BLOCKING"] = "1"
            logger.warning("Known buggy ROCm version detected - using conservative settings")
        
        return config


def get_rocm_detector() -> ROCmDetector:
    """Get singleton ROCm detector instance."""
    if not hasattr(get_rocm_detector, '_instance'):
        get_rocm_detector._instance = ROCmDetector()
    return get_rocm_detector._instance


