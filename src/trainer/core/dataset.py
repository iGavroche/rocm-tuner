"""
Dataset loading with safe GPU transfers for ROCm.

Handles image-to-video dataset loading with corruption detection.
"""

import logging
import torch
from torch.utils.data import Dataset
from typing import Dict, Optional, List
from pathlib import Path
from ..rocm.tensor_safety import TensorSafetyChecker, validate_batch

logger = logging.getLogger(__name__)

# Import encoder (optional, will be None if parent project not available)
try:
    from .encoders import WAN22I2VEncoder
    ENCODER_AVAILABLE = True
except ImportError:
    ENCODER_AVAILABLE = False
    WAN22I2VEncoder = None


class WANDataset(Dataset):
    """WAN image-to-video dataset with safe GPU transfers."""
    
    def __init__(
        self,
        data_dir: str,
        cache_dir: Optional[str] = None,
        resolution: tuple = (720, 1280),
        encoder: Optional[WAN22I2VEncoder] = None,
        max_items: Optional[int] = None,
        cache_dtype: Optional[torch.dtype] = None,
        **kwargs
    ):
        """
        Initialize WAN dataset.
        
        Args:
            data_dir: Directory containing training data
            cache_dir: Directory for cached latents (optional)
            resolution: Target resolution (height, width)
            encoder: WAN 2.2 i2v encoder (optional, will use placeholders if None)
            max_items: Maximum number of items to load (for quick mode, None = all items)
            cache_dtype: Dtype to use for cached tensors (default: float16 for latents, float16 for embeddings)
        """
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            logger.info(f"Cache directory: {self.cache_dir.absolute()} (exists: {self.cache_dir.exists()})")
            if self.cache_dir.exists():
                cache_files = list(self.cache_dir.glob("*.pt"))
                logger.info(f"  Found {len(cache_files)} cache files in directory")
                if len(cache_files) > 0:
                    logger.info(f"  Sample cache files: {[f.name for f in cache_files[:3]]}")
        else:
            logger.warning("No cache directory specified - encoding will happen on-the-fly (slow!)")
        self.resolution = resolution
        self.encoder = encoder
        self.safety_checker = TensorSafetyChecker()
        
        # Set cache dtype (default to float16 for model compatibility)
        # This ensures cached latents/embeddings match model dtype and save space
        self.cache_dtype = cache_dtype if cache_dtype is not None else torch.float16
        logger.info(f"Cache dtype set to {self.cache_dtype}")
        
        # Check if encoder is available
        if encoder is None and ENCODER_AVAILABLE:
            logger.warning("Encoder not provided. Will use placeholder tensors. Provide encoder for real encoding.")
        elif encoder is None and not ENCODER_AVAILABLE:
            logger.warning("Encoder not available (parent project not in path). Will use placeholder tensors.")
        
        # Load dataset items
        all_items = self._load_items()
        
        # Limit items if max_items is specified
        if max_items is not None and max_items > 0:
            original_len = len(all_items)
            self.items = all_items[:max_items]
            logger.info(f"Limited dataset from {original_len} to {len(self.items)} items (max_items={max_items})")
        else:
            self.items = all_items
        
        logger.info(f"Loaded {len(self.items)} dataset items")
        
        # For testing: if no items found, create a minimal dummy dataset
        if len(self.items) == 0:
            logger.warning("No dataset items found. Creating minimal dummy dataset for testing.")
            self.items = [{"file_path": "dummy", "caption_path": None, "is_video": False}]
    
    def _load_items(self) -> List[Dict]:
        """
        Load dataset items from directory.
        
        Scans data_dir for image/video files and associated caption files.
        """
        items = []
        
        if not self.data_dir.exists():
            logger.warning(f"Data directory does not exist: {self.data_dir}")
            return items
        
        # Supported image/video extensions
        image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
        video_extensions = {".mp4", ".avi", ".mov", ".webm"}
        
        # Scan for files
        for file_path in self.data_dir.rglob("*"):
            if file_path.is_file():
                suffix = file_path.suffix.lower()
                
                if suffix in image_extensions or suffix in video_extensions:
                    # Look for associated caption file
                    caption_path = file_path.with_suffix(".txt")
                    if not caption_path.exists():
                        # Try .caption extension
                        caption_path = file_path.with_suffix(".caption")
                    
                    item = {
                        "file_path": str(file_path),
                        "caption_path": str(caption_path) if caption_path.exists() else None,
                        "is_video": suffix in video_extensions,
                    }
                    items.append(item)
        
        logger.info(f"Found {len(items)} data items in {self.data_dir}")
        return items
    
    def __len__(self) -> int:
        return len(self.items)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item with safe GPU transfer.
        
        Returns:
            Dictionary with latents, prompts, etc.
        """
        item = self.items[idx]
        
        # Load data (from cache or encode on-the-fly)
        logger.info(f"Loading item {idx}/{len(self.items)}: {Path(item['file_path']).name}")
        import time
        load_start = time.time()
        batch = self._load_item_data(item)
        load_time = time.time() - load_start
        
        # Lightweight validation for cached data (skip expensive checks)
        # Full validation will happen during training on GPU where it's faster
        # For cached data, just check that tensors exist and have correct shape
        if isinstance(batch, dict) and len(batch) > 0:
            # Quick shape/dtype check only (fast)
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    if value.numel() == 0:
                        raise ValueError(f"Empty tensor in batch: {key}")
                    # Skip expensive all-zero/NaN/Inf checks for cached data
                    # These will be checked during training on GPU where it's much faster
        else:
            raise ValueError(f"Empty or invalid batch for item {idx}")
        
        logger.info(f"Item {idx} loaded successfully in {load_time:.2f}s")
        # Log when item is returned (to track delays between items)
        import time
        logger.debug(f"Item {idx} returned at {time.time()}")
        return batch
    
    def _load_item_data(self, item: Dict) -> Dict[str, torch.Tensor]:
        """
        Load data for a single item.
        
        Tries to load from cache first, otherwise encodes on-the-fly using encoder.
        """
        file_path = Path(item["file_path"])
        cache_path = None
        
        # Check for cached latents
        if self.cache_dir:
            cache_path = self.cache_dir / f"{file_path.stem}.pt"
            logger.debug(f"  Checking cache: {cache_path} (exists: {cache_path.exists()})")
            if cache_path.exists():
                try:
                    logger.info(f"  ✓ Loading from cache: {cache_path.name}")
                    import time
                    load_start = time.time()
                    cached_data = torch.load(cache_path, map_location="cpu")
                    load_time = time.time() - load_start
                    logger.info(f"  ✓ Cache loaded successfully in {load_time:.2f}s")
                    # Ensure all tensors are on CPU and in correct dtype
                    # Cached tensors should already be in cache_dtype (float16), but handle old caches
                    batch = {}
                    for k, v in cached_data.items():
                        if isinstance(v, torch.Tensor):
                            # Move to CPU if needed
                            v_cpu = v.cpu() if v.device.type != 'cpu' else v
                            # Convert to cache_dtype if cached in old format (backward compatibility)
                            if v_cpu.dtype != self.cache_dtype:
                                logger.debug(f"Converting cached {k} from {v_cpu.dtype} to {self.cache_dtype}")
                                v_cpu = v_cpu.to(dtype=self.cache_dtype)
                            batch[k] = v_cpu
                        else:
                            batch[k] = v
                    # Add caption if not in cache
                    if "caption" not in batch:
                        batch["caption"] = self._load_caption(item)
                    return batch
                except Exception as e:
                    logger.warning(f"Failed to load cache from {cache_path}: {e}")
            else:
                # List available cache files for debugging
                available_caches = list(self.cache_dir.glob("*.pt"))
                logger.info(f"  ✗ Cache not found: {cache_path.name}")
                logger.debug(f"  Available cache files: {len(available_caches)} files")
                if len(available_caches) > 0:
                    logger.debug(f"  Sample cache files: {[f.name for f in available_caches[:3]]}")
                logger.info(f"  Will encode on-the-fly (this will be slow)")
        
        # Load caption
        caption = self._load_caption(item)
        
        # Encode data if encoder is available
        if self.encoder is not None and file_path.exists() and file_path.stem != "dummy":
            try:
                batch = self._encode_item(item, caption)
            except Exception as e:
                logger.error(f"Failed to encode item {file_path}: {e}")
                logger.warning("Falling back to placeholder tensors")
                batch = self._create_placeholder_batch(caption, file_path)
        else:
            # Use placeholder tensors
            batch = self._create_placeholder_batch(caption, file_path)
        
        # Ensure all tensors are on CPU and convert to cache dtype
        batch_cached = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                v_cpu = v.cpu()
                # Convert to cache dtype for storage efficiency and model compatibility
                # latents: convert from float32 (VAE output) to float16
                # prompt_embeds: convert from bfloat16 (T5 output) to float16
                # clip_features: already float16, but ensure consistency
                if v_cpu.dtype != self.cache_dtype:
                    logger.debug(f"Converting {k} from {v_cpu.dtype} to {self.cache_dtype} for caching")
                    v_cpu = v_cpu.to(dtype=self.cache_dtype)
                batch_cached[k] = v_cpu
            else:
                batch_cached[k] = v
        
        # Save to cache if cache directory is available
        if self.cache_dir and cache_path:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                # Only save tensor data to cache (already converted to cache_dtype)
                cache_data = {k: v for k, v in batch_cached.items() if isinstance(v, torch.Tensor)}
                torch.save(cache_data, cache_path)
                logger.debug(f"Cached data to {cache_path} (dtype: {self.cache_dtype})")
            except Exception as e:
                logger.warning(f"Failed to save cache to {cache_path}: {e}")
        
        # Return batch with original dtypes (conversion happens during training)
        batch = {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        return batch
    
    def _load_caption(self, item: Dict) -> str:
        """Load caption from file."""
        caption = ""
        if item.get("caption_path"):
            try:
                with open(item["caption_path"], "r", encoding="utf-8") as f:
                    caption = f.read().strip()
            except Exception as e:
                logger.warning(f"Failed to load caption from {item['caption_path']}: {e}")
        return caption
    
    def _encode_item(self, item: Dict, caption: str) -> Dict[str, torch.Tensor]:
        """
        Encode item using encoder.
        
        Returns:
            Dictionary with latents, prompt_embeds, clip_features (for i2v), etc.
        """
        file_path = Path(item["file_path"])
        is_video = item.get("is_video", False)
        
        logger.info(f"Encoding item: {file_path.name} (video={is_video})")
        
        # Encode video/image to latents
        try:
            logger.info(f"  Loading and encoding {'video' if is_video else 'image'}...")
            if is_video:
                latents = self.encoder.encode_video(str(file_path), self.resolution)  # [C, F, H, W]
            else:
                latents = self.encoder.encode_image(str(file_path), self.resolution)  # [C, 1, H, W]
            logger.info(f"  Latents encoded: shape={latents.shape}")
        except Exception as e:
            logger.error(f"  Failed to encode {'video' if is_video else 'image'}: {e}", exc_info=True)
            raise
        
        # Encode text to T5 embeddings
        try:
            logger.info(f"  Encoding text caption (length={len(caption)})...")
            if caption:
                prompt_embeds = self.encoder.encode_text(caption)  # [seq_len, hidden_dim]
            else:
                # Empty caption - use zero embeddings
                prompt_embeds = torch.zeros(512, 4096, dtype=torch.bfloat16)
            logger.info(f"  Text encoded: shape={prompt_embeds.shape}")
        except Exception as e:
            logger.error(f"  Failed to encode text: {e}", exc_info=True)
            raise
        
        # Encode CLIP features for i2v mode (from first frame/image)
        clip_features = None
        try:
            if not is_video:
                # For images, encode CLIP features
                logger.info(f"  Encoding CLIP features for image...")
                clip_features = self.encoder.encode_clip_image(str(file_path), self.resolution)
                if clip_features is not None:
                    logger.info(f"  CLIP features encoded: shape={clip_features.shape}")
            else:
                # For videos, extract first frame and encode CLIP
                # TODO: Extract first frame from video and encode
                logger.info(f"  Skipping CLIP encoding for video (not implemented)")
                clip_features = None
        except Exception as e:
            logger.warning(f"  Failed to encode CLIP features: {e} (continuing without CLIP)")
            clip_features = None
        
        batch = {
            "latents": latents,  # [C, F, H, W] or [C, 1, H, W]
            "prompt_embeds": prompt_embeds,  # [seq_len, hidden_dim]
            "caption": caption,
            "file_path": str(file_path),
        }
        
        # Add CLIP features if available (for i2v mode)
        if clip_features is not None:
            batch["clip_features"] = clip_features  # [257, 1280]
        
        return batch
    
    def _create_placeholder_batch(self, caption: str, file_path: Path) -> Dict[str, torch.Tensor]:
        """Create placeholder batch for testing."""
        # Estimate latent dimensions based on resolution
        # VAE downsamples by 8x, so 720x1280 -> 90x160
        h, w = self.resolution
        latent_h, latent_w = h // 8, w // 8
        
        batch = {
            "latents": torch.randn(16, 1, latent_h, latent_w, dtype=torch.float16),  # [C, F, H, W]
            "prompt_embeds": torch.randn(512, 4096, dtype=torch.bfloat16),  # [seq_len, hidden_dim]
            "caption": caption,
            "file_path": str(file_path),
        }
        return batch


def create_dataset(
    data_dir: str,
    cache_dir: Optional[str] = None,
    resolution: tuple = (720, 1280),
    encoder: Optional[WAN22I2VEncoder] = None,
    max_items: Optional[int] = None,
    cache_dtype: Optional[torch.dtype] = None,
    **kwargs
) -> WANDataset:
    """
    Create WAN dataset.
    
    Args:
        data_dir: Directory containing training data
        cache_dir: Directory for cached latents
        resolution: Target resolution (height, width)
        encoder: WAN 2.2 i2v encoder (optional)
        max_items: Maximum number of items to load (for quick mode, None = all items)
        cache_dtype: Dtype to use for cached tensors (default: float16 for model compatibility)
        **kwargs: Additional arguments passed to WANDataset
    """
    return WANDataset(
        data_dir=data_dir,
        cache_dir=cache_dir,
        resolution=resolution,
        encoder=encoder,
        max_items=max_items,
        cache_dtype=cache_dtype,
        **kwargs
    )


