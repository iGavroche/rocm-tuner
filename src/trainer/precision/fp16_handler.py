"""
FP16-specific workarounds and NaN prevention for ROCm.

Handles FP16 numerical stability issues and provides workarounds.
"""

import logging
import torch
from typing import Optional, List

logger = logging.getLogger(__name__)


class FP16Handler:
    """Handle FP16-specific issues and workarounds."""
    
    def __init__(self, conservative_gradient_scale: bool = True):
        self.conservative_gradient_scale = conservative_gradient_scale
        self.nan_count = 0
        self.max_nan_count = 3
    
    def clamp_inputs(self, *tensors: torch.Tensor, min_val: float = -50.0, max_val: float = 50.0) -> List[torch.Tensor]:
        """
        Clamp tensor inputs to prevent extreme values that cause NaN in FP16.
        
        Args:
            *tensors: Tensors to clamp
            min_val: Minimum value
            max_val: Maximum value
        
        Returns:
            List of clamped tensors
        """
        clamped = []
        for tensor in tensors:
            if tensor.dtype == torch.float16:
                clamped_tensor = torch.clamp(tensor, min=min_val, max=max_val)
                if not torch.equal(tensor, clamped_tensor):
                    logger.debug(f"Clamped FP16 tensor: {tensor.min().item():.2f} to {tensor.max().item():.2f}")
                clamped.append(clamped_tensor)
            else:
                clamped.append(tensor)
        return clamped
    
    def handle_nan_in_output(self, output: torch.Tensor, name: str = "output") -> torch.Tensor:
        """
        Handle NaN values in model output.
        
        Args:
            output: Model output tensor
            name: Name for logging
        
        Returns:
            Cleaned output tensor
        """
        if torch.isnan(output).any() or torch.isinf(output).any():
            self.nan_count += 1
            logger.warning(f"NaN/Inf detected in {name} (count: {self.nan_count})")
            
            # Clamp extreme values
            output = torch.clamp(output, min=-10.0, max=10.0)
            
            # Replace NaN/Inf with small random values (better than zeros)
            if torch.isnan(output).any():
                nan_mask = torch.isnan(output)
                replacement = torch.randn_like(output) * 0.1
                output = torch.where(nan_mask, replacement, output)
            
            if torch.isinf(output).any():
                inf_mask = torch.isinf(output)
                replacement = torch.clamp(output, min=-10.0, max=10.0)
                output = torch.where(inf_mask, replacement, output)
                output = torch.nan_to_num(output, nan=0.0, posinf=10.0, neginf=-10.0)
            
            if self.nan_count >= self.max_nan_count:
                logger.error(
                    f"Multiple NaN occurrences detected ({self.nan_count}). "
                    "Strongly recommend switching to bf16 or fp32."
                )
        
        return output
    
    def get_gradient_scale(self, is_rocm: bool = True) -> float:
        """
        Get conservative gradient scale for FP16 on ROCm.
        
        Args:
            is_rocm: Whether running on ROCm
        
        Returns:
            Initial gradient scale
        """
        if is_rocm and self.conservative_gradient_scale:
            # Conservative scale for ROCm (2^10 instead of 2^16)
            return 2.0 ** 10
        else:
            # Standard scale
            return 2.0 ** 16
    
    def configure_gradient_scaler(self, accelerator, is_rocm: bool = True):
        """
        Configure gradient scaler with conservative settings for ROCm.
        
        Args:
            accelerator: Accelerate accelerator instance
            is_rocm: Whether running on ROCm
        """
        if hasattr(accelerator, 'scaler') and accelerator.scaler is not None:
            if is_rocm and self.conservative_gradient_scale:
                initial_scale = self.get_gradient_scale(is_rocm=True)
                # Initialize scaler properly - ensure _growth_tracker is set
                if accelerator.scaler._growth_tracker is None:
                    accelerator.scaler._growth_tracker = torch.tensor(
                        0, 
                        device=accelerator.device,
                        dtype=torch.int32
                    )
                accelerator.scaler._scale = torch.tensor(
                    initial_scale, 
                    device=accelerator.device,
                    dtype=torch.float32
                )
                logger.info(f"Configured conservative gradient scale for ROCm: {initial_scale}")
    
    def validate_fp16_tensor(self, tensor: torch.Tensor, name: str = "tensor") -> bool:
        """
        Validate FP16 tensor for common issues.
        
        Args:
            tensor: Tensor to validate
            name: Name for logging
        
        Returns:
            True if valid
        """
        if tensor.dtype != torch.float16:
            return True  # Not FP16, skip validation
        
        # Check for NaN
        if torch.isnan(tensor).any():
            nan_count = torch.isnan(tensor).sum().item()
            logger.warning(f"{name} contains {nan_count} NaN values")
            return False
        
        # Check for Inf
        if torch.isinf(tensor).any():
            inf_count = torch.isinf(tensor).sum().item()
            logger.warning(f"{name} contains {inf_count} Inf values")
            return False
        
        # Check for extreme values that might cause issues
        abs_max = tensor.abs().max().item()
        if abs_max > 100.0:
            logger.warning(f"{name} has extreme values (max abs: {abs_max:.2f})")
            return False
        
        return True
    
    def safe_fp16_operation(self, operation, *args, **kwargs):
        """
        Safely execute an operation with FP16 tensors.
        
        Args:
            operation: Function to execute
            *args: Function arguments
            **kwargs: Function keyword arguments
        
        Returns:
            Operation result
        """
        # Clamp inputs if they're FP16
        args_list = list(args)
        for i, arg in enumerate(args_list):
            if isinstance(arg, torch.Tensor) and arg.dtype == torch.float16:
                args_list[i] = self.clamp_inputs(arg)[0]
        
        args = tuple(args_list)
        
        # Execute operation
        result = operation(*args, **kwargs)
        
        # Handle NaN in output
        if isinstance(result, torch.Tensor):
            result = self.handle_nan_in_output(result)
        elif isinstance(result, (list, tuple)):
            result = type(result)(self.handle_nan_in_output(item) if isinstance(item, torch.Tensor) else item 
                                 for item in result)
        elif isinstance(result, dict):
            result = {k: self.handle_nan_in_output(v) if isinstance(v, torch.Tensor) else v 
                     for k, v in result.items()}
        
        return result


def get_fp16_handler(conservative_gradient_scale: bool = True) -> FP16Handler:
    """Get FP16 handler instance."""
    return FP16Handler(conservative_gradient_scale=conservative_gradient_scale)


