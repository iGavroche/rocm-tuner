"""
System health monitoring for training.

Monitors GPU memory, ROCm driver status, and system resources.
"""

import logging
import torch
from typing import Dict, Optional
from ..rocm.memory_manager import get_memory_manager
from ..rocm.detector import get_rocm_detector

logger = logging.getLogger(__name__)


class HealthMonitor:
    """Monitor system health during training."""
    
    def __init__(self):
        self.memory_manager = get_memory_manager()
        self.rocm_detector = get_rocm_detector()
        self.health_history = []
    
    def check_system_health(self) -> Dict:
        """
        Perform comprehensive system health check.
        
        Returns:
            Dictionary with health status and diagnostics
        """
        health = {
            "overall_status": "unknown",
            "rocm_available": torch.cuda.is_available(),
            "memory_health": {},
            "rocm_status": {},
            "warnings": [],
            "errors": [],
        }
        
        # Check ROCm availability
        if not health["rocm_available"]:
            health["overall_status"] = "unhealthy"
            health["errors"].append("ROCm/CUDA not available")
            return health
        
        # Check memory health
        is_healthy, health_msg = self.memory_manager.check_memory_health()
        health["memory_health"] = {
            "is_healthy": is_healthy,
            "message": health_msg,
            "info": self.memory_manager.get_memory_info(),
        }
        
        if not is_healthy:
            health["warnings"].append(f"Memory health: {health_msg}")
        
        # Check ROCm status
        rocm_results = self.rocm_detector.detect_and_test(use_cache=True)
        health["rocm_status"] = {
            "version": rocm_results.get("rocm_version"),
            "tensor_tests_passed": rocm_results.get("tensor_tests_passed", False),
            "recommendation": rocm_results.get("recommendation", "unknown"),
        }
        
        if not rocm_results.get("tensor_tests_passed", False):
            health["warnings"].append("ROCm tensor tests failed")
        
        # Determine overall status
        if health["errors"]:
            health["overall_status"] = "unhealthy"
        elif health["warnings"]:
            health["overall_status"] = "degraded"
        else:
            health["overall_status"] = "healthy"
        
        return health
    
    def pre_training_check(self) -> bool:
        """
        Perform pre-training health check.
        
        Returns:
            True if system is ready for training
        """
        health = self.check_system_health()
        
        if health["overall_status"] == "unhealthy":
            logger.error("Pre-training health check failed:")
            for error in health["errors"]:
                logger.error(f"  - {error}")
            return False
        
        if health["overall_status"] == "degraded":
            logger.warning("Pre-training health check shows warnings:")
            for warning in health["warnings"]:
                logger.warning(f"  - {warning}")
        
        logger.info("Pre-training health check passed")
        return True
    
    def monitor_during_training(self, step: int, interval: int = 100):
        """
        Monitor health during training at specified intervals.
        
        Args:
            step: Current training step
            interval: Check interval (steps)
        """
        if step % interval == 0:
            health = self.check_system_health()
            self.health_history.append((step, health))
            
            if health["overall_status"] == "unhealthy":
                logger.error(f"Health check failed at step {step}")
            elif health["overall_status"] == "degraded":
                logger.warning(f"Health check warnings at step {step}")


def get_health_monitor() -> HealthMonitor:
    """Get singleton health monitor instance."""
    if not hasattr(get_health_monitor, '_instance'):
        get_health_monitor._instance = HealthMonitor()
    return get_health_monitor._instance


