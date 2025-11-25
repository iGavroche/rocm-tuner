"""
LoRA network creation for WAN architecture.

Handles WAN-specific target module detection and LoRA network creation.
"""

import logging
import torch
import torch.nn as nn
from typing import List, Optional, Dict

logger = logging.getLogger(__name__)

# Patch torch.distributed.tensor BEFORE importing PEFT
# This fixes the AttributeError: module 'torch.distributed' has no attribute 'tensor'
# PEFT checks for torch.distributed.tensor.DTensor during initialization, so we need
# to inject a mock before PEFT is imported
try:
    import torch.distributed as dist
    if not hasattr(dist, 'tensor'):
        # Create mock DTensor class and inject into torch.distributed
        class MockDTensor:
            """Mock DTensor class to prevent PEFT AttributeError"""
            pass
        
        # Create a mock tensor module with DTensor class
        class MockTensorModule:
            DTensor = MockDTensor
        
        # Inject into torch.distributed
        dist.tensor = MockTensorModule()
        logger.debug("Injected mock torch.distributed.tensor for PEFT compatibility")
except (AttributeError, ImportError) as e:
    # torch.distributed might not be available, but that's okay
    logger.debug(f"Could not patch torch.distributed.tensor: {e}")

# Additional patch for PEFT's _get_in_out_features function
# This provides a fallback if the mock DTensor doesn't work
def _patch_peft_compatibility():
    """Patch PEFT to handle missing torch.distributed.tensor"""
    try:
        import peft.tuners.tuners_utils
        # Check if function exists and needs patching
        if hasattr(peft.tuners.tuners_utils, '_get_in_out_features'):
            original_get_in_out = peft.tuners.tuners_utils._get_in_out_features
            
            # Wrap the original function to catch the AttributeError at runtime
            def patched_get_in_out_features(module):
                """Patched version that handles missing torch.distributed.tensor"""
                try:
                    # Try to call original function
                    return original_get_in_out(module)
                except AttributeError as e:
                    if "torch.distributed" in str(e) or "tensor" in str(e) or "DTensor" in str(e):
                        # Handle the missing DTensor case
                        if isinstance(module, nn.Linear):
                            return (module.in_features, module.out_features)
                        return (None, None)
                    else:
                        # Re-raise if it's a different AttributeError
                        raise
                except Exception as e:
                    # Catch any other exception and try fallback
                    if isinstance(module, nn.Linear):
                        logger.warning(f"PEFT _get_in_out_features failed with {e}, using fallback")
                        return (module.in_features, module.out_features)
                    return (None, None)
            
            # Apply the patch
            peft.tuners.tuners_utils._get_in_out_features = patched_get_in_out_features
            logger.debug("Patched PEFT _get_in_out_features for PyTorch compatibility")
    except (ImportError, AttributeError) as e:
        # PEFT not available yet, will patch after import
        logger.debug(f"PEFT not available for patching yet: {e}")
        pass

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
    # Patch after import (additional safety measure)
    _patch_peft_compatibility()
except ImportError:
    PEFT_AVAILABLE = False
    LoraConfig = None
    get_peft_model = None
    TaskType = None


class WANLoRANetwork:
    """LoRA network for WAN models."""
    
    def __init__(
        self,
        model: nn.Module,
        target_modules: Optional[List[str]] = None,
        rank: int = 32,
        alpha: float = 32.0,
        **kwargs
    ):
        """
        Initialize LoRA network for WAN model.
        
        Args:
            model: WAN model to apply LoRA to
            target_modules: List of target module names (auto-detected if None)
            rank: LoRA rank (dimension)
            alpha: LoRA alpha (scaling factor)
        """
        self.model = model
        self.rank = rank
        self.alpha = alpha
        
        # Auto-detect target modules if not provided
        if target_modules is None:
            target_modules = self._detect_target_modules(model)
        
        self.target_modules = target_modules
        logger.info(f"LoRA network: rank={rank}, alpha={alpha}, target_modules={len(target_modules)}")
    
    def _detect_target_modules(self, model: nn.Module) -> List[str]:
        """
        Auto-detect WAN-specific target modules.
        
        WAN architecture uses:
        - blocks[i].self_attn.{q,k,v,o} for self-attention
        - blocks[i].cross_attn.{q,k,v,o} for cross-attention
        - blocks[i].ffn.{0,2} for feed-forward networks
        
        IMPORTANT: Only detects Linear layers, as PEFT only supports Linear, Conv, Embedding, etc.
        """
        target_modules = []
        
        # WAN-specific patterns - ONLY match Linear layers
        for name, module in model.named_modules():
            # Only process Linear layers
            if not isinstance(module, nn.Linear):
                continue
                
            # Self-attention: blocks.*.self_attn.{q,k,v,o}
            if "self_attn" in name and any(x in name for x in ["q", "k", "v", "o"]):
                target_modules.append(name)
            # Cross-attention: blocks.*.cross_attn.{q,k,v,o}
            elif "cross_attn" in name and any(x in name for x in ["q", "k", "v", "o"]):
                target_modules.append(name)
            # Feed-forward: blocks.*.ffn.{0,2} (first and last linear layers)
            elif "ffn" in name and ("0" in name.split(".")[-1] or "2" in name.split(".")[-1]):
                target_modules.append(name)
        
        if not target_modules:
            logger.warning("No WAN target modules detected, using fallback patterns")
            # Fallback: look for Linear layers in attention and MLP
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    if "attn" in name or "mlp" in name or "ffn" in name:
                        target_modules.append(name)
        
        logger.info(f"Detected {len(target_modules)} target modules for LoRA (all Linear layers)")
        return target_modules
    
    def apply_lora(self):
        """Apply LoRA to target modules using PEFT."""
        if not PEFT_AVAILABLE:
            raise ImportError(
                "PEFT library is required for LoRA. Install it with: pip install peft"
            )
        
        # Check if model is already wrapped with PEFT
        if hasattr(self.model, 'peft_config') or hasattr(self.model, 'base_model'):
            logger.info("Model is already wrapped with PEFT, skipping application")
            return
        
        # Convert target module names to PEFT format
        # PEFT can match either full paths or just module names
        # We'll use the full module paths to be more specific and avoid matching wrong modules
        peft_target_modules = []
        for name in self.target_modules:
            # Verify the module is actually a Linear layer before adding
            try:
                module = dict(self.model.named_modules())[name]
                if isinstance(module, nn.Linear):
                    # Use the full module path for more specific matching
                    peft_target_modules.append(name)
                else:
                    logger.warning(f"Skipping non-Linear module: {name} (type: {type(module).__name__})")
            except KeyError:
                logger.warning(f"Module not found: {name}, skipping")
        
        # If no target modules found, use defaults (but only if they exist in the model)
        if not peft_target_modules:
            logger.warning("No target modules detected, trying default patterns")
            # Try to find default patterns in the model
            default_patterns = ["q", "k", "v", "o"]
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Linear):
                    module_name = name.split(".")[-1]
                    if module_name in default_patterns and module_name not in peft_target_modules:
                        peft_target_modules.append(module_name)
                    # Also check for ffn.0 and ffn.2 patterns
                    if "ffn" in name and (name.endswith(".0") or name.endswith(".2")):
                        if name not in peft_target_modules:
                            peft_target_modules.append(name)
            
            if not peft_target_modules:
                raise ValueError("Could not detect any valid LoRA target modules in the model")
        
        logger.info(f"Applying PEFT LoRA with target modules: {peft_target_modules}")
        
        # Create LoRA config
        lora_config = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            target_modules=peft_target_modules,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False,  # Set to True for inference-only
        )
        
        # Apply PEFT to model
        # Note: PEFT compatibility patch should already be applied at module import time
        self.model = get_peft_model(self.model, lora_config)
        
        # Log trainable parameters if available
        try:
            trainable_params = self.model.num_parameters(only_trainable=True)
            logger.info(f"LoRA applied successfully. Trainable parameters: {trainable_params:,}")
        except (AttributeError, TypeError):
            # Some models (like mocks) don't have num_parameters method
            logger.info("LoRA applied successfully (parameter count not available)")
    
    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        """Get list of trainable LoRA parameters."""
        if hasattr(self.model, 'get_nb_trainable_parameters'):
            # PEFT model
            return [p for p in self.model.parameters() if p.requires_grad]
        else:
            return [p for p in self.model.parameters() if p.requires_grad]
    
    def save_weights(self, path: str):
        """Save LoRA weights to file using PEFT."""
        if not PEFT_AVAILABLE:
            raise ImportError("PEFT library is required for saving LoRA weights")
        
        if hasattr(self.model, 'save_pretrained'):
            # PEFT model has save_pretrained method
            self.model.save_pretrained(path)
            logger.info(f"LoRA weights saved to {path}")
        else:
            raise NotImplementedError("Model is not a PEFT model, cannot save weights. Apply LoRA first with apply_lora().")


def create_lora_network(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
    target_modules: Optional[List[str]] = None
) -> WANLoRANetwork:
    """Create LoRA network for WAN model."""
    return WANLoRANetwork(
        model=model,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha
    )


