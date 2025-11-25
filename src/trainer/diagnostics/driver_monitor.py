"""
GPU Driver crash detection and monitoring.

Detects driver crashes by monitoring CUDA/ROCm availability and responsiveness.
"""

import logging
import torch
import time
import json
from pathlib import Path
from typing import Dict, List, Optional
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)


class DriverMonitor:
    """
    Monitors GPU driver status for crashes and recoveries.
    
    Detects crashes by:
    1. Checking CUDA/ROCm availability
    2. Testing driver responsiveness with simple operations
    3. Monitoring for sudden unavailability
    4. Tracking recovery events
    """
    
    def __init__(self, check_interval: float = 1.0, log_file: Optional[str] = None):
        """
        Initialize driver monitor.
        
        Args:
            check_interval: Minimum time between checks (seconds)
            log_file: Optional path to log file for crash history
        """
        self.check_interval = check_interval
        self.last_check_time = time.time()
        self.crash_count = 0
        self.recovery_count = 0
        self.crash_history: List[Dict] = []
        self.is_crashed = False
        self.last_known_good = time.time()
        self.log_file = log_file
        
        # Track recent CUDA operations for crash detection
        self.recent_operations = deque(maxlen=10)
        self.operation_timeout = 5.0  # Seconds to wait for operation
        
        # Initialize log file if provided
        if self.log_file:
            log_path = Path(self.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Write header
            with open(log_path, 'w') as f:
                f.write(f"# Driver Crash Log - Started {datetime.now().isoformat()}\n")
                f.write(f"# Format: timestamp, type, message, details\n\n")
        
    def check_driver_status(self, force: bool = False) -> Dict:
        """
        Check the GPU driver status.
        
        Args:
            force: Force check even if interval hasn't passed
            
        Returns:
            Dictionary with status information
        """
        current_time = time.time()
        
        # Rate limit checks
        if not force and (current_time - self.last_check_time) < self.check_interval:
            return self._get_last_status()
        
        self.last_check_time = current_time
        
        status = {
            "timestamp": current_time,
            "is_crashed": False,
            "is_recovered": False,
            "message": "Driver is healthy",
            "cuda_available": False,
            "driver_responsive": False,
        }
        
        # Check 1: CUDA/ROCm availability
        cuda_available = torch.cuda.is_available()
        status["cuda_available"] = cuda_available
        
        if not cuda_available:
            # Driver definitely crashed or not available
            if not self.is_crashed:
                # New crash detected
                self.crash_count += 1
                self.is_crashed = True
                status["is_crashed"] = True
                status["message"] = "GPU driver crash detected: CUDA/ROCm not available"
                crash_entry = {
                    "timestamp": current_time,
                    "type": "unavailable",
                    "message": "CUDA/ROCm became unavailable"
                }
                self.crash_history.append(crash_entry)
                logger.error(f"[DRIVER CRASH #{self.crash_count}] CUDA/ROCm not available at {current_time:.2f}")
                self._log_crash_to_file(crash_entry)
            return status
        
        # Check 2: Driver responsiveness (try simple operation)
        try:
            # Try a simple CUDA operation with timeout
            test_tensor = torch.zeros(1, device="cuda:0")
            _ = test_tensor + 1  # Simple operation
            del test_tensor
            
            # If we get here, driver is responsive
            status["driver_responsive"] = True
            
            # Check if we just recovered from a crash
            if self.is_crashed:
                self.recovery_count += 1
                self.is_crashed = False
                status["is_recovered"] = True
                status["message"] = f"GPU driver recovered (crash #{self.crash_count})"
                recovery_time = current_time - self.last_known_good
                logger.warning(
                    f"[DRIVER RECOVERY #{self.recovery_count}] "
                    f"Driver recovered after {recovery_time:.2f}s. "
                    f"Total crashes: {self.crash_count}"
                )
                recovery_entry = {
                    "timestamp": current_time,
                    "type": "recovery",
                    "downtime": recovery_time,
                    "message": f"Driver recovered after {recovery_time:.2f}s"
                }
                self.crash_history.append(recovery_entry)
                self._log_crash_to_file(recovery_entry)
            
            self.last_known_good = current_time
            
        except RuntimeError as e:
            # Driver operation failed - likely crash
            if not self.is_crashed:
                self.crash_count += 1
                self.is_crashed = True
                status["is_crashed"] = True
                status["message"] = f"GPU driver crash detected: {str(e)}"
                crash_entry = {
                    "timestamp": current_time,
                    "type": "runtime_error",
                    "error": str(e),
                    "message": f"CUDA operation failed: {e}"
                }
                self.crash_history.append(crash_entry)
                logger.error(f"[DRIVER CRASH #{self.crash_count}] Runtime error: {e}")
                self._log_crash_to_file(crash_entry)
            else:
                # Still crashed
                status["is_crashed"] = True
                status["message"] = f"GPU driver still crashed: {str(e)}"
                
        except Exception as e:
            # Unexpected error - log it
            logger.warning(f"Unexpected error during driver check: {e}")
            status["message"] = f"Driver check error: {str(e)}"
        
        return status
    
    def check_after_operation(self, operation_name: str = "unknown") -> Optional[Dict]:
        """
        Check driver status after a GPU operation.
        
        This should be called after any significant GPU operation to catch
        crashes that happen during operations.
        
        Args:
            operation_name: Name of the operation that just completed
            
        Returns:
            Status dict if crash detected, None otherwise
        """
        try:
            # Quick check: try a simple operation
            test = torch.zeros(1, device="cuda:0")
            del test
            return None  # Driver is fine
        except RuntimeError as e:
            # Driver crashed during operation
            if not self.is_crashed:
                self.crash_count += 1
                self.is_crashed = True
                crash_info = {
                    "timestamp": time.time(),
                    "type": "operation_crash",
                    "operation": operation_name,
                    "error": str(e),
                    "message": f"Driver crashed during {operation_name}: {e}"
                }
                self.crash_history.append(crash_info)
                logger.error(
                    f"[DRIVER CRASH #{self.crash_count}] "
                    f"Crash during {operation_name}: {e}"
                )
                self._log_crash_to_file(crash_info)
                return {
                    "is_crashed": True,
                    "message": f"Driver crashed during {operation_name}",
                    "error": str(e),
                    "operation": operation_name
                }
        except Exception:
            # Driver not available
            if not self.is_crashed:
                self.crash_count += 1
                self.is_crashed = True
                logger.error(f"[DRIVER CRASH #{self.crash_count}] Driver unavailable after {operation_name}")
        return None
    
    def _get_last_status(self) -> Dict:
        """Get last known status without checking."""
        return {
            "timestamp": self.last_check_time,
            "is_crashed": self.is_crashed,
            "message": "Using cached status (rate limited)",
        }
    
    def get_stats(self) -> Dict:
        """
        Get driver monitoring statistics.
        
        Returns:
            Dictionary with crash/recovery statistics
        """
        return {
            "total_crashes": self.crash_count,
            "total_recoveries": self.recovery_count,
            "is_currently_crashed": self.is_crashed,
            "last_10_crashes": self.crash_history[-10:],
            "crash_rate": self.crash_count / max(1, (time.time() - self.last_known_good) / 3600) if self.last_known_good > 0 else 0,
        }
    
    def _log_crash_to_file(self, entry: Dict):
        """Log crash/recovery entry to file."""
        if self.log_file:
            try:
                with open(self.log_file, 'a') as f:
                    timestamp_str = datetime.fromtimestamp(entry.get('timestamp', time.time())).isoformat()
                    entry_type = entry.get('type', 'unknown')
                    message = entry.get('message', '')
                    details = json.dumps({k: v for k, v in entry.items() if k not in ['timestamp', 'type', 'message']})
                    f.write(f"{timestamp_str},{entry_type},{message},{details}\n")
            except Exception as e:
                logger.warning(f"Failed to write crash log to file: {e}")
    
    def log_summary(self):
        """Log a summary of driver status."""
        stats = self.get_stats()
        logger.info("=" * 60)
        logger.info("GPU Driver Monitoring Summary")
        logger.info("=" * 60)
        logger.info(f"Total crashes detected: {stats['total_crashes']}")
        logger.info(f"Total recoveries: {stats['total_recoveries']}")
        logger.info(f"Currently crashed: {stats['is_currently_crashed']}")
        if stats['last_10_crashes']:
            logger.info("Recent crashes:")
            for crash in stats['last_10_crashes']:
                logger.info(f"  - {crash.get('message', 'Unknown crash')} at {crash.get('timestamp', 0):.2f}")
        if self.log_file:
            logger.info(f"Crash log saved to: {self.log_file}")
        logger.info("=" * 60)


def get_driver_monitor(check_interval: float = 1.0, log_file: Optional[str] = None) -> DriverMonitor:
    """
    Get singleton instance of DriverMonitor.
    
    Args:
        check_interval: Minimum time between checks (seconds)
        log_file: Optional path to log file for crash history
        
    Returns:
        DriverMonitor instance
    """
    if not hasattr(get_driver_monitor, "_instance"):
        get_driver_monitor._instance = DriverMonitor(check_interval=check_interval, log_file=log_file)
    elif log_file and not get_driver_monitor._instance.log_file:
        # Update log file if not set
        get_driver_monitor._instance.log_file = log_file
    return get_driver_monitor._instance

