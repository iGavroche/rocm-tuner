"""
WAN 2.2 i2v 14B model loading with ROCm workarounds.

Handles high/low noise model switching and timestep boundaries.
"""

import logging
import torch
import os
import sys
from typing import Optional, Dict, Tuple
from pathlib import Path
from ..rocm.memory_manager import get_memory_manager
from ..rocm.fallback import get_fallback_manager
from ..rocm.tensor_safety import TensorSafetyChecker

logger = logging.getLogger(__name__)

# Import from local WAN modules
try:
    from ..wan.modules.model import load_wan_model
    from ..wan.configs import i2v_A14B
    WAN_LOADING_AVAILABLE = True
except ImportError as e:
    logger.error(f"Could not import WAN model loading: {e}")
    logger.error("WAN model files may be missing. Check that all required files are copied.")
    WAN_LOADING_AVAILABLE = False
    load_wan_model = None
    i2v_A14B = None


class WANModelLoader:
    """Load WAN 2.2 i2v 14B models with ROCm optimizations."""
    
    def __init__(self):
        self.memory_manager = get_memory_manager()
        self.fallback_manager = get_fallback_manager()
        self.config = None
    
    def load_model(
        self,
        model_path: str,
        high_noise_path: Optional[str] = None,
        device: torch.device = None,
        dtype: Optional[torch.dtype] = None,
        timestep_boundary: float = 0.900,
        **kwargs
    ) -> Dict:
        """
        Load WAN 2.2 i2v 14B model(s).
        
        Args:
            model_path: Path to low noise model
            high_noise_path: Path to high noise model (optional)
            device: Target device
            dtype: Model dtype
            timestep_boundary: Timestep boundary for switching models (0.0-1.0)
            **kwargs: Additional loading options
        
        Returns:
            Dictionary with loaded models and metadata
        """
        if device is None:
            device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        
        logger.info(f"Loading WAN 2.2 i2v 14B model from {model_path}")
        
        # Configure memory management
        env_vars = self.memory_manager.configure_environment()
        for key, value in env_vars.items():
            import os
            os.environ[key] = value
        
        # Check memory health before loading
        is_healthy, health_msg = self.memory_manager.check_memory_health(required_gb=20.0)
        if not is_healthy:
            logger.warning(f"Memory health check: {health_msg}")
            self.memory_manager.cleanup_memory(aggressive=True)
        
        # Load low noise model
        logger.info("Loading low noise model...")
        model_low = self._load_single_model(
            model_path, device=device, dtype=dtype, **kwargs
        )
        
        models = {
            "low_noise": model_low,
            "high_noise": None,
            "timestep_boundary": timestep_boundary,
            "device": device,
            "dtype": dtype,
        }
        
        # Load high noise model if provided
        if high_noise_path:
            logger.info(f"Loading high noise model from {high_noise_path}")
            
            # Move low noise model to CPU to free GPU memory
            logger.info("Moving low noise model to CPU to free GPU memory")
            model_low = model_low.to("cpu")
            self.memory_manager.cleanup_memory(aggressive=True)
            
            # Load high noise model
            model_high = self._load_single_model(
                high_noise_path, device=device, dtype=dtype, **kwargs
            )
            
            models["high_noise"] = model_high
            
            # Move low noise model back to GPU if not using CPU offloading
            if not kwargs.get("offload_inactive", False):
                logger.info("Moving low noise model back to GPU")
                model_low = model_low.to(device)
                self.memory_manager.cleanup_memory()
                models["low_noise"] = model_low
        
        logger.info("Model loading complete")
        return models
    
    def _load_single_model(
        self,
        model_path: str,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        **kwargs
    ) -> torch.nn.Module:
        """
        Load a single WAN model with ROCm optimizations.
        
        Args:
            model_path: Path to model checkpoint (.safetensors)
            device: Target device for model
            dtype: Target dtype (if None, uses model's native dtype)
            **kwargs: Additional loading options
        
        Returns:
            Loaded WAN model
        """
        if not WAN_LOADING_AVAILABLE:
            raise ImportError(
                "WAN model loading not available. "
                "Parent project (musubi_tuner) must be installed or in path."
            )
        
        # Validate model path
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading WAN model from {model_path}")
        
        # Determine attention mode and other settings
        attn_mode = kwargs.get("attn_mode", "torch")  # Default to torch, can use "flash" if available
        split_attn = kwargs.get("split_attn", False)
        loading_device = kwargs.get("loading_device", device)
        fp8_scaled = kwargs.get("fp8_scaled", False)
        disable_numpy_memmap = kwargs.get("disable_numpy_memmap", False)
        
        # Use CPU for loading if specified (saves GPU memory)
        if kwargs.get("load_on_cpu", False):
            loading_device = torch.device("cpu")
            logger.info("Loading model on CPU first to save GPU memory")
        
        # Auto-detect dtype from model if not specified
        if dtype is None:
            # Try to detect from filename
            if "fp16" in str(model_path).lower():
                dtype = torch.float16
            elif "bf16" in str(model_path).lower() or "bfloat16" in str(model_path).lower():
                dtype = torch.bfloat16
            elif "fp32" in str(model_path).lower() or "float32" in str(model_path).lower():
                dtype = torch.float32
            else:
                # Default to FP16 for WAN 2.2 models
                dtype = torch.float16
                logger.info(f"Dtype not specified, defaulting to {dtype}")
        
        # Use i2v_A14B config for WAN 2.2 i2v 14B models
        config = i2v_A14B
        
        # Load model using parent project's loader
        try:
            model = load_wan_model(
                config=config,
                device=device,
                dit_path=str(model_path),
                attn_mode=attn_mode,
                split_attn=split_attn,
                loading_device=loading_device,
                dit_weight_dtype=dtype if not fp8_scaled else None,
                fp8_scaled=fp8_scaled,
                lora_weights_list=None,  # No LoRA weights during initial load
                lora_multipliers=None,
                use_scaled_mm=kwargs.get("use_scaled_mm", False),
                disable_numpy_memmap=disable_numpy_memmap,
            )
            
            logger.info(f"Successfully loaded model from {model_path}")
            
            # Verify model is on correct device
            if next(model.parameters()).device != device:
                logger.info(f"Moving model from {next(model.parameters()).device} to {device}")
                model = model.to(device)
            
            # Verify model dtype
            actual_dtype = next(model.parameters()).dtype
            if dtype is not None and actual_dtype != dtype:
                logger.warning(
                    f"Model dtype mismatch: expected {dtype}, got {actual_dtype}. "
                    f"This may be intentional if model was loaded with different dtype."
                )
            
            return model
            
        except Exception as e:
            logger.error(f"Failed to load WAN model from {model_path}: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e
    
    def get_model_for_timestep(self, models: Dict, timestep: float) -> torch.nn.Module:
        """
        Get the appropriate model for a given timestep.
        
        Args:
            models: Dictionary from load_model()
            timestep: Current timestep (0.0-1.0)
        
        Returns:
            Model to use for this timestep
        """
        boundary = models.get("timestep_boundary", 0.900)
        
        if timestep >= boundary:
            # Use high noise model
            if models["high_noise"] is not None:
                return models["high_noise"]
            else:
                logger.warning("High noise model not available, using low noise model")
                return models["low_noise"]
        else:
            # Use low noise model
            return models["low_noise"]


def get_model_loader() -> WANModelLoader:
    """Get singleton model loader instance."""
    if not hasattr(get_model_loader, '_instance'):
        get_model_loader._instance = WANModelLoader()
    return get_model_loader._instance


