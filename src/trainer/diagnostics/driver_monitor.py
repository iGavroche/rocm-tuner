"""
GPU driver crash detection and monitoring.

Detects driver crashes/recovery events during training.
"""

import logging
import torch
from typing import Dict, Optional, List
from datetime import datetime

logger = logging.getLogger(__name__)


class DriverMonitor:
    """Monitor GPU driver for crashes and recovery events."""
    
    def __init__(self):
        self.crash_count = 0
        self.recovery_count = 0
        self.last_device_check = None
        self.device_history = []
        self.crash_events = []
        
    def check_driver_status(self) -> Dict:
        """
        Check if GPU driver is responsive and detect crashes.
        
        Returns:
            Dictionary with driver status information
        """
        status = {
            "is_available": False,
            "is_responsive": False,
            "device_name": None,
            "crash_detected": False,
            "recovery_detected": False,
            "error": None
        }
        
        if not torch.cuda.is_available():
            status["error"] = "CUDA/ROCm not available"
            return status
        
        status["is_available"] = True
        
        try:
            # Try to get device properties (will fail if driver crashed)
            device = torch.device("cuda:0")
            props = torch.cuda.get_device_properties(device)
            status["device_name"] = props.name
            
            # Try a simple operation to check responsiveness
            test_tensor = torch.zeros(10, device=device)
            result = test_tensor.sum()
            if result.item() == 0:
                status["is_responsive"] = True
            else:
                status["error"] = "Device operation returned unexpected result"
                
        except RuntimeError as e:
            # Driver crash or device error
            error_msg = str(e)
            if "driver" in error_msg.lower() or "device" in error_msg.lower():
                status["crash_detected"] = True
                self.crash_count += 1
                self.crash_events.append({
                    "timestamp": datetime.now().isoformat(),
                    "error": error_msg
                })
                logger.error(f"GPU driver crash detected: {error_msg}")
            status["error"] = error_msg
        except Exception as e:
            status["error"] = str(e)
            logger.warning(f"Unexpected error checking driver status: {e}")
        
        # Check for recovery (device was unavailable, now available)
        current_check = {
            "timestamp": datetime.now().isoformat(),
            "is_available": status["is_available"],
            "is_responsive": status["is_responsive"]
        }
        
        if self.last_device_check is not None:
            was_unavailable = not self.last_device_check["is_available"] or not self.last_device_check["is_responsive"]
            is_now_available = status["is_available"] and status["is_responsive"]
            
            if was_unavailable and is_now_available:
                status["recovery_detected"] = True
                self.recovery_count += 1
                logger.warning(f"GPU driver recovery detected (crash #{self.recovery_count})")
        
        self.last_device_check = current_check
        self.device_history.append(current_check)
        
        # Keep only last 100 checks
        if len(self.device_history) > 100:
            self.device_history = self.device_history[-100:]
        
        return status
    
    def get_crash_stats(self) -> Dict:
        """Get driver crash statistics."""
        return {
            "total_crashes": self.crash_count,
            "total_recoveries": self.recovery_count,
            "crash_events": self.crash_events[-10:],  # Last 10 crashes
            "device_history": self.device_history[-20:]  # Last 20 checks
        }
    
    def suggest_recovery(self) -> List[str]:
        """Suggest recovery strategies based on crash history."""
        suggestions = []
        
        if self.crash_count > 0:
            suggestions.append("GPU driver crashes detected - training may be affected")
            suggestions.append("Consider reducing batch size to lower memory pressure")
            suggestions.append("Enable CPU fallback for critical operations")
            suggestions.append("Check Windows Event Viewer for driver crash logs")
            suggestions.append("Update GPU drivers if crashes persist")
            suggestions.append("Consider using CPU encoding for VAE to avoid crashes")
        
        return suggestions


def get_driver_monitor() -> DriverMonitor:
    """Get singleton driver monitor instance."""
    if not hasattr(get_driver_monitor, "_instance"):
        get_driver_monitor._instance = DriverMonitor()
    return get_driver_monitor._instance

