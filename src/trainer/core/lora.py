"""
LoRA network creation for WAN architecture.

Handles WAN-specific target module detection and LoRA network creation using PEFT.
"""

import logging
import torch
import torch.nn as nn
from typing import List, Optional, Dict
from pathlib import Path

logger = logging.getLogger(__name__)

# Workaround for PEFT compatibility issue with torch.distributed.tensor on ROCm
# PEFT tries to access torch.distributed.tensor.DTensor which may not exist on all platforms
# This must be done BEFORE importing PEFT
try:
    # Try to access torch.distributed.tensor to see if it exists
    _ = torch.distributed.tensor
except AttributeError:
    # Create a dummy tensor module to prevent AttributeError in PEFT
    class DummyTensor:
        class DTensor:
            pass
    torch.distributed.tensor = DummyTensor()

# Import PEFT
try:
    from peft import LoraConfig, get_peft_model, TaskType
    # Try to import save_peft_model - it may be in different locations in different PEFT versions
    try:
        from peft.utils import save_peft_model
    except ImportError:
        try:
            from peft import save_peft_model
        except ImportError:
            # PEFT models have save_pretrained method, so we can use that instead
            save_peft_model = None
    PEFT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"PEFT not available: {e}. LoRA functionality will not work.")
    PEFT_AVAILABLE = False
    LoraConfig = None
    get_peft_model = None
    TaskType = None
    save_peft_model = None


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
        - blocks[i].self_attn.{q,k,v,o} for self-attention (Linear layers)
        - blocks[i].cross_attn.{q,k,v,o} for cross-attention (Linear layers)
        - blocks[i].ffn.{0,2} for feed-forward networks (Linear layers)
        
        IMPORTANT: PEFT only supports Linear, Embedding, Conv layers, not custom modules.
        So we must target the Linear layers inside attention modules, not the modules themselves.
        """
        target_modules = []
        
        # WAN-specific patterns - only target Linear layers
        for name, module in model.named_modules():
            # Only target actual Linear layers, not the parent modules
            if not isinstance(module, nn.Linear):
                continue
            
            # Self-attention Linear layers: blocks.*.self_attn.{q,k,v,o}
            # Must check that name ends with .q, .k, .v, or .o (not just contains)
            if "self_attn" in name:
                # Check if this Linear layer is directly inside self_attn (ends with .q, .k, .v, or .o)
                name_parts = name.split(".")
                if len(name_parts) > 0:
                    last_part = name_parts[-1]
                    if last_part in ["q", "k", "v", "o"]:
                        # Verify the parent is self_attn
                        if len(name_parts) > 1 and name_parts[-2] == "self_attn":
                            target_modules.append(name)
            
            # Cross-attention Linear layers: blocks.*.cross_attn.{q,k,v,o,k_img,v_img}
            elif "cross_attn" in name:
                name_parts = name.split(".")
                if len(name_parts) > 0:
                    last_part = name_parts[-1]
                    # Check for standard attention layers or i2v-specific layers
                    if last_part in ["q", "k", "v", "o", "k_img", "v_img"]:
                        # Verify the parent is cross_attn
                        if len(name_parts) > 1 and name_parts[-2] == "cross_attn":
                            target_modules.append(name)
            
            # Feed-forward Linear layers: blocks.*.ffn.{0,2}
            elif "ffn" in name:
                # FFN is a Sequential with Linear layers at indices 0 and 2
                name_parts = name.split(".")
                if len(name_parts) > 0:
                    last_part = name_parts[-1]
                    # Check if it's the first (0) or last (2) Linear layer in the Sequential
                    if last_part in ["0", "2"]:
                        # Verify the parent is ffn
                        if len(name_parts) > 1 and name_parts[-2] == "ffn":
                            target_modules.append(name)
        
        if not target_modules:
            logger.warning("No WAN target modules detected, using fallback patterns")
            # Fallback: look for any Linear layers in attention and MLP/FFN
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    if "attn" in name or "mlp" in name or "ffn" in name:
                        target_modules.append(name)
        
        logger.info(f"Detected {len(target_modules)} target modules for LoRA")
        # Log a few examples for debugging
        if target_modules:
            logger.debug(f"Example target modules: {target_modules[:5]}")
        
        return target_modules
    
    def apply_lora(self):
        """Apply LoRA to target modules using PEFT."""
        if not PEFT_AVAILABLE:
            raise ImportError(
                "PEFT library not available. Install with: pip install peft"
            )
        
        if len(self.target_modules) == 0:
            raise ValueError(
                "No target modules found. Cannot apply LoRA without target modules."
            )
        
        logger.info(f"Applying LoRA to {len(self.target_modules)} target modules")
        # Log first few target modules for debugging
        if self.target_modules:
            logger.info(f"Sample target modules: {self.target_modules[:5]}")
            # Verify all targets are Linear layers (check first 10)
            invalid_targets = []
            for target_name in self.target_modules[:10]:
                try:
                    # Get the module by name
                    parts = target_name.split(".")
                    current = self.model
                    for part in parts:
                        current = getattr(current, part)
                    if not isinstance(current, nn.Linear):
                        invalid_targets.append((target_name, type(current).__name__))
                except (AttributeError, TypeError) as e:
                    logger.warning(f"Could not verify target module {target_name}: {e}")
            
            if invalid_targets:
                logger.error(f"Found {len(invalid_targets)} invalid target modules (not Linear layers):")
                for target_name, module_type in invalid_targets:
                    logger.error(f"  {target_name} -> {module_type}")
                raise ValueError(
                    f"Invalid target modules detected. PEFT only supports Linear, Embedding, and Conv layers. "
                    f"Found {len(invalid_targets)} invalid targets. Please check target module detection."
                )
        
        # Create PEFT LoRA config
        # IMPORTANT: PEFT target_modules must be exact module names (e.g., "blocks.0.self_attn.q")
        # PEFT will match these exactly, so we must only include Linear layer names
        peft_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,  # Generic task type
            r=self.rank,
            lora_alpha=self.alpha,
            target_modules=self.target_modules,  # List of exact module names
            lora_dropout=0.0,  # No dropout by default (can be configured via kwargs)
            bias="none",  # Don't train bias
            inference_mode=False,  # Training mode
        )
        
        # Apply PEFT to model
        try:
            self.model = get_peft_model(self.model, peft_config)
            logger.info("LoRA successfully applied to model")
            
            # Print trainable parameters summary
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            logger.info(
                f"Trainable parameters: {trainable_params:,} / {total_params:,} "
                f"({100 * trainable_params / total_params:.2f}%)"
            )
        except Exception as e:
            logger.error(f"Failed to apply LoRA: {e}")
            raise RuntimeError(f"LoRA application failed: {e}") from e
    
    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        """Get list of trainable LoRA parameters."""
        # Get all trainable parameters (PEFT only trains LoRA weights)
        # PEFT automatically sets requires_grad=True for LoRA parameters and False for base model
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if not trainable_params:
            # Check if PEFT was applied by looking for PEFT-specific attributes
            has_peft = (
                hasattr(self.model, "peft_config") or 
                hasattr(self.model, "save_pretrained")
            )
            
            if not has_peft:
                logger.error("PEFT not applied to model. get_trainable_params() called before apply_lora()?")
                return []
            
            # PEFT was applied but no trainable parameters found - this is a problem
            logger.error(
                "No trainable parameters found after PEFT application. "
                "This may indicate a problem with PEFT configuration or model structure."
            )
            # Log some diagnostic info
            total_params = list(self.model.parameters())
            logger.error(f"Total parameters: {len(total_params)}")
            # Try to find any parameters with 'lora' in their name
            lora_params = [name for name, _ in self.model.named_parameters() if 'lora' in name.lower()]
            if lora_params:
                logger.error(f"Found {len(lora_params)} parameters with 'lora' in name, but none are trainable")
                logger.error(f"Sample LoRA parameter names: {lora_params[:5]}")
            return []
        
        logger.info(f"Found {len(trainable_params)} trainable parameters for optimizer")
        return trainable_params
    
    def _transform_key_for_comfyui(self, name: str) -> str:
        """
        Transform LoRA key to ComfyUI-compatible format.
        
        ComfyUI expects: base_model.model.blocks.0.cross_attn.k.lora_A.default.weight
        
        Args:
            name: Original parameter name from PEFT model
            
        Returns:
            Transformed key name compatible with ComfyUI
        """
        # ComfyUI expects: base_model.model.blocks.0.cross_attn.k.lora_A.default.weight
        # PEFT saves as: base_model.model.blocks.0.cross_attn.k.lora_A.weight
        # We need to add .default. before .weight
        
        # First, handle the base_model.model. prefix
        if name.startswith("base_model.model."):
            # Already has correct prefix
            transformed = name
        elif name.startswith("base_model."):
            # Has base_model. but missing .model. - add it
            transformed = name.replace("base_model.", "base_model.model.", 1)
        elif name.startswith("model.blocks."):
            # Has model.blocks. - add base_model. prefix
            transformed = "base_model." + name
        elif name.startswith("blocks."):
            # Just blocks. - add base_model.model. prefix
            transformed = "base_model.model." + name
        else:
            # Unknown format - try to add base_model.model. prefix
            # This handles edge cases
            transformed = "base_model.model." + name
        
        # Now add .default. before .weight for lora_A and lora_B
        # ComfyUI expects: .lora_A.default.weight and .lora_B.default.weight
        # Only add .default. if it's not already present
        if ".lora_A.default.weight" not in transformed and ".lora_A.weight" in transformed:
            transformed = transformed.replace(".lora_A.weight", ".lora_A.default.weight")
        if ".lora_B.default.weight" not in transformed and ".lora_B.weight" in transformed:
            transformed = transformed.replace(".lora_B.weight", ".lora_B.default.weight")
        
        return transformed
    
    def save_weights(self, path: str):
        """Save LoRA weights to file using PEFT."""
        if not PEFT_AVAILABLE:
            raise ImportError("PEFT library not available")
        
        if not hasattr(self.model, "save_pretrained"):
            raise RuntimeError(
                "LoRA not applied to model. Call apply_lora() before saving weights."
            )
        
        path_obj = Path(path)
        
        # If path is a file, save as single file; if directory, save PEFT format
        if path_obj.suffix == '.safetensors':
            # Save as single safetensors file with ComfyUI-compatible key format
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            import safetensors.torch
            lora_state_dict = {}
            
            # Collect LoRA parameters and transform keys for ComfyUI compatibility
            # ComfyUI expects: base_model.model.blocks.0.cross_attn.k.lora_A.default.weight
            sample_keys = []
            for name, param in self.model.named_parameters():
                if "lora" in name.lower() and param.requires_grad:
                    sample_keys.append(name)
                    # Transform key to ComfyUI format
                    comfyui_name = self._transform_key_for_comfyui(name)
                    lora_state_dict[comfyui_name] = param.cpu()
            
            if lora_state_dict:
                safetensors.torch.save_file(lora_state_dict, str(path_obj))
                logger.info(f"Saved LoRA weights to {path_obj} (ComfyUI format)")
                logger.info(f"Total LoRA parameters: {len(lora_state_dict)}")
                if sample_keys:
                    logger.info(f"Original key format (sample): {sample_keys[0]}")
                    logger.info(f"Transformed key format (sample): {list(lora_state_dict.keys())[0]}")
            else:
                raise RuntimeError("No LoRA parameters found to save")
        else:
            # Save as PEFT directory format (adapter_model.safetensors + adapter_config.json)
            path_obj.mkdir(parents=True, exist_ok=True)
            try:
                # Use PEFT's save method, then transform keys for ComfyUI compatibility
                if hasattr(self.model, "save_pretrained"):
                    # PEFT model has save_pretrained method
                    self.model.save_pretrained(str(path_obj), safe_serialization=True)
                    adapter_path = path_obj / "adapter_model.safetensors"
                    config_path = path_obj / "adapter_config.json"
                    
                    # Load the saved adapter and transform keys for ComfyUI
                    if adapter_path.exists():
                        import safetensors.torch
                        # Load the saved adapter
                        saved_dict = safetensors.torch.load_file(str(adapter_path))
                        
                        # Transform keys to ComfyUI format
                        comfyui_dict = {}
                        for name, tensor in saved_dict.items():
                            comfyui_name = self._transform_key_for_comfyui(name)
                            comfyui_dict[comfyui_name] = tensor
                        
                        # Re-save with transformed keys
                        safetensors.torch.save_file(comfyui_dict, str(adapter_path))
                        logger.info(f"Saved LoRA weights to {adapter_path} (ComfyUI format)")
                        logger.info(f"Saved LoRA config to {config_path}")
                        logger.info(f"Total LoRA parameters: {len(comfyui_dict)}")
                        if comfyui_dict:
                            logger.info(f"Sample key: {list(comfyui_dict.keys())[0]}")
                    else:
                        logger.warning(f"Adapter file not found at {adapter_path} after save_pretrained")
                elif save_peft_model is not None:
                    # Use save_peft_model utility if available
                    save_peft_model(self.model, str(path_obj))
                    adapter_path = path_obj / "adapter_model.safetensors"
                    logger.info(f"Saved LoRA weights to {adapter_path}")
                else:
                    # Fallback: save state dict manually with ComfyUI-compatible keys
                    import safetensors.torch
                    lora_state_dict = {}
                    for name, param in self.model.named_parameters():
                        if "lora" in name.lower() and param.requires_grad:
                            # Transform key to ComfyUI format
                            comfyui_name = self._transform_key_for_comfyui(name)
                            lora_state_dict[comfyui_name] = param.cpu()
                    
                    if lora_state_dict:
                        safetensors_path = path_obj / "adapter_model.safetensors"
                        safetensors.torch.save_file(lora_state_dict, str(safetensors_path))
                        logger.info(f"Saved LoRA weights to {safetensors_path} (ComfyUI format)")
                        logger.info(f"Total LoRA parameters: {len(lora_state_dict)}")
                        if lora_state_dict:
                            logger.info(f"Sample key: {list(lora_state_dict.keys())[0]}")
                    else:
                        raise RuntimeError("No LoRA parameters found to save")
            except Exception as e:
                logger.error(f"Failed to save LoRA weights: {e}")
                raise RuntimeError(f"LoRA weight saving failed: {e}") from e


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


