"""
CPU fallback strategies for critical operations when ROCm corruption is detected.

Provides seamless device switching for text encoder, VAE, and other critical components.
"""

import logging
import torch
from typing import Optional, Callable, Any, Tuple
from .tensor_safety import TensorSafetyChecker

logger = logging.getLogger(__name__)


class CPUFallbackManager:
    """Manage CPU fallbacks for critical operations."""
    
    def __init__(self):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        self.cpu_device = torch.device("cpu")
        self.fallback_enabled = {
            "text_encoder": False,
            "vae": False,
            "model_forward": False,
        }
        self.fallback_counts = {
            "text_encoder": 0,
            "vae": 0,
            "model_forward": 0,
        }
    
    def should_use_cpu_fallback(self, operation: str, 
                                 check_memory: bool = True,
                                 min_free_gb: float = 10.0) -> bool:
        """
        Determine if CPU fallback should be used for an operation.
        
        Args:
            operation: Operation name (e.g., "text_encoder", "vae")
            check_memory: Check GPU memory availability
            min_free_gb: Minimum free GPU memory required (GB)
        
        Returns:
            True if CPU fallback should be used
        """
        # If already enabled for this operation, use it
        if self.fallback_enabled.get(operation, False):
            return True
        
        # Check GPU memory if requested
        if check_memory and torch.cuda.is_available():
            try:
                free_gb = (torch.cuda.get_device_properties(0).total_memory - 
                          torch.cuda.memory_reserved(0)) / (1024**3)
                if free_gb < min_free_gb:
                    logger.warning(f"Low GPU memory ({free_gb:.2f} GB), enabling CPU fallback for {operation}")
                    self.fallback_enabled[operation] = True
                    return True
            except Exception as e:
                logger.warning(f"Failed to check GPU memory: {e}")
        
        return False
    
    def enable_fallback(self, operation: str, reason: str = ""):
        """Enable CPU fallback for a specific operation."""
        if not self.fallback_enabled.get(operation, False):
            self.fallback_enabled[operation] = True
            logger.info(f"Enabled CPU fallback for {operation}" + (f": {reason}" if reason else ""))
    
    def disable_fallback(self, operation: str):
        """Disable CPU fallback for a specific operation."""
        if self.fallback_enabled.get(operation, False):
            self.fallback_enabled[operation] = False
            logger.info(f"Disabled CPU fallback for {operation}")
    
    def with_cpu_fallback(self, operation: str, func: Callable, *args, 
                         check_result: bool = True, **kwargs) -> Tuple[Any, bool]:
        """
        Execute a function with CPU fallback if GPU fails or produces corrupted results.
        
        Args:
            operation: Operation name for logging
            func: Function to execute
            *args: Function arguments
            check_result: If True, validate result for corruption
            **kwargs: Function keyword arguments
        
        Returns:
            (result, used_cpu): Function result and whether CPU was used
        """
        # Check if CPU fallback is enabled
        use_cpu = self.should_use_cpu_fallback(operation)
        
        if use_cpu:
            # Move model/inputs to CPU if needed
            args_cpu = self._move_to_cpu(args)
            kwargs_cpu = self._move_to_cpu(kwargs)
            
            try:
                result = func(*args_cpu, **kwargs_cpu)
                self.fallback_counts[operation] += 1
                
                # Move result back to GPU if it's a tensor
                if isinstance(result, torch.Tensor):
                    result = result.to(self.device)
                elif isinstance(result, (list, tuple)):
                    result = type(result)(self._move_to_gpu(item) for item in result)
                elif isinstance(result, dict):
                    result = {k: self._move_to_gpu(v) for k, v in result.items()}
                
                return result, True
            except Exception as e:
                logger.error(f"CPU fallback failed for {operation}: {e}")
                raise
        
        # Try GPU first
        try:
            result = func(*args, **kwargs)
            
            # Check result for corruption if requested
            if check_result:
                if isinstance(result, torch.Tensor):
                    is_valid, error = TensorSafetyChecker.validate_tensor(result, name=operation)
                    if not is_valid:
                        logger.warning(f"GPU result corrupted for {operation}: {error}, falling back to CPU")
                        return self.with_cpu_fallback(operation, func, *args, check_result=False, **kwargs)
                elif isinstance(result, (list, tuple)):
                    for i, item in enumerate(result):
                        if isinstance(item, torch.Tensor):
                            is_valid, error = TensorSafetyChecker.validate_tensor(item, name=f"{operation}[{i}]")
                            if not is_valid:
                                logger.warning(f"GPU result corrupted for {operation}[{i}]: {error}, falling back to CPU")
                                return self.with_cpu_fallback(operation, func, *args, check_result=False, **kwargs)
            
            return result, False
            
        except torch.cuda.OutOfMemoryError as e:
            logger.warning(f"GPU OOM for {operation}: {e}, falling back to CPU")
            self.enable_fallback(operation, "OOM")
            return self.with_cpu_fallback(operation, func, *args, check_result=False, **kwargs)
        except Exception as e:
            logger.warning(f"GPU operation failed for {operation}: {e}, falling back to CPU")
            self.enable_fallback(operation, str(e))
            return self.with_cpu_fallback(operation, func, *args, check_result=False, **kwargs)
    
    def _move_to_cpu(self, obj: Any) -> Any:
        """Recursively move tensors to CPU."""
        if isinstance(obj, torch.Tensor):
            return obj.cpu() if obj.device.type == "cuda" else obj
        elif isinstance(obj, (list, tuple)):
            return type(obj)(self._move_to_cpu(item) for item in obj)
        elif isinstance(obj, dict):
            return {k: self._move_to_cpu(v) for k, v in obj.items()}
        elif hasattr(obj, 'to'):
            # Model or module
            try:
                return obj.to(self.cpu_device)
            except Exception:
                return obj
        else:
            return obj
    
    def _move_to_gpu(self, obj: Any) -> Any:
        """Recursively move tensors to GPU."""
        if isinstance(obj, torch.Tensor):
            return obj.to(self.device) if obj.device.type == "cpu" else obj
        elif isinstance(obj, (list, tuple)):
            return type(obj)(self._move_to_gpu(item) for item in obj)
        elif isinstance(obj, dict):
            return {k: self._move_to_gpu(v) for k, v in obj.items()}
        elif hasattr(obj, 'to'):
            # Model or module
            try:
                return obj.to(self.device)
            except Exception:
                return obj
        else:
            return obj
    
    def text_encoder_fallback(self, text_encoder, inputs, **kwargs):
        """
        Text encoder with automatic CPU fallback.
        
        This is a known ROCm issue - text encoder often fails on GPU.
        """
        def encode_func(*args, **kw):
            return text_encoder(*args, **kw)
        
        result, used_cpu = self.with_cpu_fallback(
            "text_encoder", encode_func, inputs, check_result=True, **kwargs
        )
        
        return result
    
    def vae_fallback(self, vae, inputs, **kwargs):
        """
        VAE with automatic CPU fallback for memory-intensive operations.
        """
        def vae_func(*args, **kw):
            return vae(*args, **kw)
        
        result, used_cpu = self.with_cpu_fallback(
            "vae", vae_func, inputs, check_result=True, **kwargs
        )
        
        return result
    
    def get_fallback_stats(self) -> dict:
        """Get statistics about CPU fallback usage."""
        return {
            "enabled": self.fallback_enabled.copy(),
            "counts": self.fallback_counts.copy(),
        }


def get_fallback_manager() -> CPUFallbackManager:
    """Get singleton fallback manager instance."""
    if not hasattr(get_fallback_manager, '_instance'):
        get_fallback_manager._instance = CPUFallbackManager()
    return get_fallback_manager._instance


