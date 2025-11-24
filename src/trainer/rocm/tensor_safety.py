"""
Tensor corruption detection and validation for ROCm.

Detects zeros, NaN, stale values, and other corruption issues.
"""

import logging
import torch
from typing import Tuple, Optional, Dict

logger = logging.getLogger(__name__)


class TensorSafetyChecker:
    """Check tensors for corruption and validate transfers."""
    
    @staticmethod
    def validate_tensor(tensor: torch.Tensor, name: str = "tensor", 
                       check_zeros: bool = True, check_nan: bool = True,
                       check_inf: bool = True, check_stale: bool = False,
                       reference: Optional[torch.Tensor] = None) -> Tuple[bool, Optional[str]]:
        """
        Validate a tensor for corruption.
        
        Args:
            tensor: Tensor to validate
            name: Name for logging
            check_zeros: Check if tensor is all zeros
            check_nan: Check for NaN values
            check_inf: Check for Inf values
            check_stale: Check for suspiciously constant values (stale memory)
            reference: Reference tensor to compare against (for transfer validation)
        
        Returns:
            (is_valid, error_message): Validation result
        """
        if tensor is None:
            return False, f"{name} is None"
        
        # Check for all zeros
        if check_zeros and (tensor == 0).all():
            return False, f"{name} is all zeros (corruption detected)"
        
        # Check for NaN
        if check_nan and torch.isnan(tensor).any():
            nan_count = torch.isnan(tensor).sum().item()
            total = tensor.numel()
            return False, f"{name} contains {nan_count}/{total} NaN values"
        
        # Check for Inf
        if check_inf and torch.isinf(tensor).any():
            inf_count = torch.isinf(tensor).sum().item()
            total = tensor.numel()
            return False, f"{name} contains {inf_count}/{total} Inf values"
        
        # Check for stale values (suspiciously constant)
        if check_stale:
            if tensor.numel() > 100:  # Only check for large tensors
                unique_values = torch.unique(tensor)
                if len(unique_values) < 10:  # Very few unique values suggests stale memory
                    return False, f"{name} has suspiciously few unique values ({len(unique_values)}), possible stale memory"
        
        # Compare with reference (for transfer validation)
        if reference is not None:
            if tensor.shape != reference.shape:
                return False, f"{name} shape mismatch: {tensor.shape} vs {reference.shape}"
            
            if tensor.dtype != reference.dtype:
                return False, f"{name} dtype mismatch: {tensor.dtype} vs {reference.dtype}"
            
            # Move both to CPU for comparison
            tensor_cpu = tensor.cpu() if tensor.device.type == "cuda" else tensor
            ref_cpu = reference.cpu() if reference.device.type == "cuda" else reference
            
            if not torch.allclose(tensor_cpu, ref_cpu, atol=1e-5, rtol=1e-5):
                max_diff = (tensor_cpu - ref_cpu).abs().max().item()
                return False, f"{name} values differ from reference (max diff: {max_diff:.2e})"
        
        return True, None
    
    @staticmethod
    def validate_transfer(cpu_tensor: torch.Tensor, gpu_tensor: torch.Tensor,
                         name: str = "tensor") -> Tuple[bool, Optional[str]]:
        """
        Validate a CPU→GPU transfer.
        
        Args:
            cpu_tensor: Original CPU tensor
            gpu_tensor: Transferred GPU tensor
            name: Name for logging
        
        Returns:
            (is_valid, error_message): Validation result
        """
        # Validate GPU tensor itself
        is_valid, error = TensorSafetyChecker.validate_tensor(
            gpu_tensor, name=f"{name} (GPU)", check_zeros=True, check_nan=True
        )
        if not is_valid:
            return False, error
        
        # Compare with CPU tensor
        return TensorSafetyChecker.validate_tensor(
            gpu_tensor, name=f"{name} (transfer)", reference=cpu_tensor
        )
    
    @staticmethod
    def safe_transfer(cpu_tensor: torch.Tensor, device: torch.device,
                     name: str = "tensor", max_retries: int = 3) -> Tuple[torch.Tensor, bool, Optional[str]]:
        """
        Safely transfer a tensor from CPU to GPU with validation.
        
        Args:
            cpu_tensor: Tensor to transfer
            device: Target device
            name: Name for logging
            max_retries: Maximum number of retry attempts
        
        Returns:
            (gpu_tensor, success, error_message): Transfer result
        """
        # Validate CPU tensor first
        is_valid, error = TensorSafetyChecker.validate_tensor(
            cpu_tensor, name=f"{name} (CPU)", check_zeros=False  # CPU zeros might be valid
        )
        if not is_valid:
            return None, False, f"CPU tensor invalid: {error}"
        
        # Try transfer with retries
        for attempt in range(max_retries):
            try:
                gpu_tensor = cpu_tensor.to(device)
                
                # Validate transfer
                is_valid, error = TensorSafetyChecker.validate_transfer(cpu_tensor, gpu_tensor, name)
                if is_valid:
                    return gpu_tensor, True, None
                
                # Transfer failed validation, retry
                logger.warning(f"Transfer validation failed (attempt {attempt + 1}/{max_retries}): {error}")
                if attempt < max_retries - 1:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
            except Exception as e:
                error = f"Transfer exception: {e}"
                logger.warning(f"Transfer failed (attempt {attempt + 1}/{max_retries}): {error}")
                if attempt < max_retries - 1:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
        
        return None, False, f"Transfer failed after {max_retries} attempts: {error}"
    
    @staticmethod
    def get_tensor_stats(tensor: torch.Tensor) -> Dict:
        """Get statistics about a tensor for diagnostics."""
        if tensor is None:
            return {"error": "Tensor is None"}
        
        stats = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
            "numel": tensor.numel(),
        }
        
        try:
            tensor_cpu = tensor.cpu() if tensor.device.type == "cuda" else tensor
            stats.update({
                "min": tensor_cpu.min().item(),
                "max": tensor_cpu.max().item(),
                "mean": tensor_cpu.mean().item(),
                "std": tensor_cpu.std().item(),
                "has_nan": torch.isnan(tensor_cpu).any().item(),
                "has_inf": torch.isinf(tensor_cpu).any().item(),
                "is_all_zeros": (tensor_cpu == 0).all().item(),
                "zero_count": (tensor_cpu == 0).sum().item(),
                "nan_count": torch.isnan(tensor_cpu).sum().item() if stats["has_nan"] else 0,
                "inf_count": torch.isinf(tensor_cpu).sum().item() if stats["has_inf"] else 0,
            })
        except Exception as e:
            stats["error"] = f"Failed to compute stats: {e}"
        
        return stats


def validate_batch(batch: Dict[str, torch.Tensor], check_keys: Optional[list] = None) -> Tuple[bool, Dict]:
    """
    Validate a training batch for corruption.
    
    Args:
        batch: Dictionary of tensors
        check_keys: Specific keys to check (None = check all)
    
    Returns:
        (is_valid, diagnostics): Validation result and diagnostics
    """
    if check_keys is None:
        check_keys = list(batch.keys())
    
    diagnostics = {
        "valid_keys": [],
        "invalid_keys": [],
        "errors": {}
    }
    
    all_valid = True
    
    for key in check_keys:
        if key not in batch:
            continue
        
        tensor = batch[key]
        is_valid, error = TensorSafetyChecker.validate_tensor(
            tensor, name=key, check_zeros=True, check_nan=True, check_inf=True
        )
        
        if is_valid:
            diagnostics["valid_keys"].append(key)
        else:
            all_valid = False
            diagnostics["invalid_keys"].append(key)
            diagnostics["errors"][key] = error
            logger.error(f"Batch validation failed for '{key}': {error}")
    
    return all_valid, diagnostics


