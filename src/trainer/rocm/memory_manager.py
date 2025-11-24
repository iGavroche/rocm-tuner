"""
Unified memory management for ROCm, especially for gfx1151 (Strix Halo).

Handles unified memory systems, memory fragmentation, and dedicated VRAM forcing.
"""

import os
import logging
import torch
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class ROCmMemoryManager:
    """Manage GPU memory for unified memory systems."""
    
    def __init__(self):
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else None
        self.is_unified_memory = False
        self.dedicated_vram_size = None
        self._detect_memory_architecture()
    
    def _detect_memory_architecture(self):
        """Detect if system uses unified memory (e.g., gfx1151/Strix Halo)."""
        if not torch.cuda.is_available():
            return
        
        try:
            # Get total memory
            total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            
            # Unified memory systems typically have very large total memory (>50GB)
            # or we can check via environment variables
            self.is_unified_memory = (
                total_mem > 50.0 or  # Large total memory suggests unified
                os.environ.get("HSA_XNACK", "0") == "1" or  # Unified memory enabled
                "gfx1151" in torch.cuda.get_device_name(0).lower()  # Strix Halo
            )
            
            if self.is_unified_memory:
                logger.info(f"Detected unified memory system (total: {total_mem:.2f} GB)")
                # Try to get dedicated VRAM size
                # For gfx1151, dedicated VRAM is typically 96GB
                if "gfx1151" in torch.cuda.get_device_name(0).lower():
                    self.dedicated_vram_size = 96 * 1024  # 96GB in MB
                    logger.info("Detected gfx1151 (Strix Halo) - 96GB dedicated VRAM")
            else:
                logger.info(f"Detected dedicated GPU memory (total: {total_mem:.2f} GB)")
                self.dedicated_vram_size = int(total_mem * 1024)  # Convert to MB
        except Exception as e:
            logger.warning(f"Failed to detect memory architecture: {e}")
    
    def configure_environment(self) -> Dict[str, str]:
        """
        Configure environment variables for optimal memory management.
        
        Returns:
            Dictionary of environment variables to set
        """
        env_vars = {}
        
        if self.is_unified_memory and self.dedicated_vram_size:
            # Force device memory pool initialization for dedicated VRAM
            # This prevents PyTorch from defaulting to unified memory
            env_vars["HIP_INITIAL_DM_SIZE"] = str(self.dedicated_vram_size)
            logger.info(f"Setting HIP_INITIAL_DM_SIZE={self.dedicated_vram_size} MB")
        
        # Memory allocator configuration
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        
        return env_vars
    
    def get_memory_info(self) -> Dict:
        """Get current GPU memory information."""
        if not torch.cuda.is_available():
            return {"error": "CUDA/ROCm not available"}
        
        try:
            allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved(0) / (1024**3)  # GB
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            free = total - reserved
            
            return {
                "allocated_gb": allocated,
                "reserved_gb": reserved,
                "total_gb": total,
                "free_gb": free,
                "is_unified": self.is_unified_memory,
            }
        except Exception as e:
            logger.error(f"Failed to get memory info: {e}")
            return {"error": str(e)}
    
    def check_memory_health(self, required_gb: float = 0.0) -> Tuple[bool, str]:
        """
        Check if GPU memory is healthy and has enough free memory.
        
        Args:
            required_gb: Required free memory in GB
            
        Returns:
            (is_healthy, message): Health status and message
        """
        info = self.get_memory_info()
        
        if "error" in info:
            return False, f"Memory check failed: {info['error']}"
        
        free = info["free_gb"]
        
        # Check if we have enough free memory
        if free < required_gb:
            return False, f"Insufficient free memory: {free:.2f} GB < {required_gb:.2f} GB required"
        
        # Check for potential fragmentation (large reserved but small free)
        reserved = info["reserved_gb"]
        if reserved > 0 and free / reserved < 0.1:  # Less than 10% of reserved is free
            return False, f"Potential memory fragmentation: {free:.2f} GB free, {reserved:.2f} GB reserved"
        
        return True, f"Memory healthy: {free:.2f} GB free"
    
    def cleanup_memory(self, aggressive: bool = False):
        """
        Clean up GPU memory.
        
        Args:
            aggressive: If True, perform aggressive cleanup (multiple passes)
        """
        if not torch.cuda.is_available():
            return
        
        try:
            # Standard cleanup
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            if aggressive:
                # Aggressive cleanup: multiple passes
                for _ in range(3):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                
                # Try to force garbage collection
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                
                logger.info("Performed aggressive memory cleanup")
            else:
                logger.debug("Performed standard memory cleanup")
        except Exception as e:
            logger.warning(f"Memory cleanup failed: {e}")
    
    def defragment_memory(self) -> bool:
        """
        Attempt to defragment GPU memory.
        
        Note: This is a workaround for unified memory systems where
        PyTorch's allocator may not properly release reserved memory.
        
        Returns:
            True if defragmentation was attempted
        """
        if not torch.cuda.is_available():
            return False
        
        try:
            # Get current state
            info_before = self.get_memory_info()
            reserved_before = info_before.get("reserved_gb", 0)
            
            # Allocate and free a large block to force allocator to release reserved memory
            # This is a workaround for unified memory systems
            if reserved_before > 10.0:  # Only if we have significant reserved memory
                try:
                    # Allocate a large block
                    large_block = torch.empty(int(reserved_before * 0.1 * 1024**3), 
                                            dtype=torch.float32, device=self.device)
                    # Free it immediately
                    del large_block
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    
                    info_after = self.get_memory_info()
                    reserved_after = info_after.get("reserved_gb", 0)
                    
                    if reserved_after < reserved_before:
                        logger.info(f"Memory defragmentation: {reserved_before:.2f} GB → {reserved_after:.2f} GB reserved")
                        return True
                except torch.cuda.OutOfMemoryError:
                    # Expected if we can't allocate the block
                    pass
            
            return False
        except Exception as e:
            logger.warning(f"Memory defragmentation failed: {e}")
            return False
    
    def monitor_memory(self, interval_seconds: int = 10):
        """
        Monitor GPU memory usage (for debugging).
        
        Args:
            interval_seconds: How often to log memory info
        """
        import time
        
        logger.info("Starting memory monitoring...")
        try:
            while True:
                info = self.get_memory_info()
                if "error" not in info:
                    logger.info(
                        f"Memory: {info['allocated_gb']:.2f} GB allocated, "
                        f"{info['reserved_gb']:.2f} GB reserved, "
                        f"{info['free_gb']:.2f} GB free"
                    )
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            logger.info("Memory monitoring stopped")


def get_memory_manager() -> ROCmMemoryManager:
    """Get singleton memory manager instance."""
    if not hasattr(get_memory_manager, '_instance'):
        get_memory_manager._instance = ROCmMemoryManager()
    return get_memory_manager._instance


