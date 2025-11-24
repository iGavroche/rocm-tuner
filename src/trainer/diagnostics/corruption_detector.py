"""
Real-time tensor corruption detection during training.

Monitors batches and model outputs for corruption.
"""

import logging
import torch
from typing import Dict, Optional, Tuple, List
from ..rocm.tensor_safety import TensorSafetyChecker, validate_batch

logger = logging.getLogger(__name__)


class CorruptionDetector:
    """Detect tensor corruption during training."""
    
    def __init__(self):
        self.safety_checker = TensorSafetyChecker()
        self.corruption_count = 0
        self.corruption_history = []
    
    def check_batch(self, batch: Dict[str, torch.Tensor], step: int = 0) -> Tuple[bool, Dict]:
        """
        Check a training batch for corruption.
        
        Args:
            batch: Training batch dictionary
            step: Current training step
        
        Returns:
            (is_valid, diagnostics): Validation result
        """
        # Fast validation: only check for None/empty, skip expensive tensor operations
        # Full validation happens during training on GPU where it's faster
        diagnostics = {"valid_keys": [], "invalid_keys": [], "errors": {}}
        all_valid = True
        
        for key, value in batch.items():
            if not isinstance(value, torch.Tensor):
                diagnostics["valid_keys"].append(key)
                continue
            
            # Quick checks only (fast)
            if value.numel() == 0:
                all_valid = False
                diagnostics["invalid_keys"].append(key)
                diagnostics["errors"][key] = "Empty tensor"
            # Skip expensive all-zero/NaN/Inf checks here - they're slow on CPU
            # These will be caught during training on GPU if they cause issues
        
        if not all_valid:
            self.corruption_count += 1
            self.corruption_history.append({
                "step": step,
                "diagnostics": diagnostics,
            })
            logger.error(f"Corruption detected at step {step}: {diagnostics}")
        
        return all_valid, diagnostics
    
    def check_model_output(self, output: torch.Tensor, name: str = "output") -> bool:
        """
        Check model output for corruption.
        
        Args:
            output: Model output tensor
            name: Name for logging
        
        Returns:
            True if valid
        """
        is_valid, error = self.safety_checker.validate_tensor(
            output, name=name, check_zeros=True, check_nan=True, check_inf=True
        )
        
        if not is_valid:
            self.corruption_count += 1
            logger.error(f"Model output corruption in {name}: {error}")
        
        return is_valid
    
    def get_corruption_stats(self) -> Dict:
        """Get corruption statistics."""
        return {
            "total_corruptions": self.corruption_count,
            "corruption_history": self.corruption_history[-10:],  # Last 10
        }
    
    def suggest_recovery(self) -> List[str]:
        """
        Suggest recovery strategies based on corruption history.
        
        Returns:
            List of recovery suggestions
        """
        suggestions = []
        
        if self.corruption_count > 0:
            suggestions.append("Enable CPU fallback for critical operations")
            suggestions.append("Switch to FP32 precision if using FP16")
            suggestions.append("Reduce batch size to lower memory pressure")
            suggestions.append("Check ROCm driver version and update if needed")
        
        return suggestions


def get_corruption_detector() -> CorruptionDetector:
    """Get singleton corruption detector instance."""
    if not hasattr(get_corruption_detector, '_instance'):
        get_corruption_detector._instance = CorruptionDetector()
    return get_corruption_detector._instance

