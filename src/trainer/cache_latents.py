"""
Pre-cache latents and encodings for WAN 2.2 i2v training.

This script encodes all images/videos in the dataset and caches:
- VAE latents
- T5 text embeddings
- CLIP image features (for i2v mode)

Usage:
    python -m trainer.cache_latents --config configs/wan_i2v_14b.toml --cache_dir ./cache
"""

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from tqdm import tqdm
import torch

# Add src to path
src_path = Path(__file__).parent.parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from src.utils.config import load_config
from src.trainer.core.encoders import create_encoder, ENCODERS_AVAILABLE
from src.trainer.core.dataset import create_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main caching function."""
    parser = argparse.ArgumentParser(description="Cache latents and encodings for WAN 2.2 i2v training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration TOML file"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./cache",
        help="Directory to save cached latents"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Get model and dataset configuration
    model_config = config.get("model", {})
    dataset_config = config.get("dataset", {})
    
    # Determine data directory
    data_dir = dataset_config.get("data_dir", "./data")
    
    # Load dataset.toml if specified
    dataset_toml_path = dataset_config.get("dataset_config")
    if dataset_toml_path:
        try:
            dataset_toml = load_config(dataset_toml_path)
            if "datasets" in dataset_toml and len(dataset_toml["datasets"]) > 0:
                ds_entry = dataset_toml["datasets"][0]
                if "data_dir" not in dataset_config:
                    data_dir = ds_entry.get("image_directory", data_dir)
                logger.info(f"Loaded dataset configuration from {dataset_toml_path}")
        except Exception as e:
            logger.warning(f"Failed to load dataset.toml from {dataset_toml_path}: {e}")
    
    # Check if encoder is available
    if not ENCODERS_AVAILABLE:
        logger.error("Encoders not available. Please ensure all required dependencies are installed.")
        logger.error("Required dependencies: ftfy, regex, transformers, safetensors, accelerate")
        sys.exit(1)
    
    # Get encoder paths
    vae_path = model_config.get("vae_path")
    t5_path = model_config.get("t5_path")
    clip_path = model_config.get("clip_path")
    
    if not vae_path or not t5_path:
        logger.error("VAE or T5 path not provided in config.")
        logger.error("Please add vae_path and t5_path to [model] section in config file.")
        sys.exit(1)
    
    # Create encoder
    logger.info("Creating WAN 2.2 i2v encoder...")
    logger.info("Using GPU for encoding (same as ComfyUI - should work safely)")
    try:
        # Use GPU for encoding (ComfyUI does this successfully on ROCm)
        # Fixed VAE input format and added better error handling
        encoder = create_encoder(
            vae_path=vae_path,
            t5_path=t5_path,
            clip_path=clip_path,
            device=None,  # Auto-detect (will use cuda:0 if available)
            use_cpu_fallback=False,  # Use GPU for speed (like ComfyUI)
        )
        logger.info("Encoder created successfully (GPU encoding enabled)")
    except Exception as e:
        logger.error(f"Failed to create encoder: {e}")
        raise
    
    # Create dataset (this will trigger encoding and caching)
    logger.info(f"Loading dataset from {data_dir}")
    dataset = create_dataset(
        data_dir=data_dir,
        cache_dir=args.cache_dir,
        resolution=tuple(dataset_config.get("resolution", [720, 1280])),
        encoder=encoder,
    )
    
    logger.info(f"Dataset loaded: {len(dataset)} items")
    
    # Setup progress tracking
    cache_path = Path(args.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    progress_file = cache_path / ".cache_progress.json"
    
    # Load existing progress
    completed_indices = set()
    failed_indices = set()
    if progress_file.exists():
        try:
            with open(progress_file, 'r') as f:
                progress = json.load(f)
                completed_indices = set(progress.get("completed", []))
                failed_indices = set(progress.get("failed", []))
                logger.info(f"Resuming: {len(completed_indices)} already cached, {len(failed_indices)} previously failed")
        except Exception as e:
            logger.warning(f"Failed to load progress file: {e}")
    
    # Pre-cache all items
    logger.info(f"Caching {len(dataset)} items to {args.cache_dir}...")
    logger.info("This may take a while. Encoding is performed on-the-fly and cached.")
    logger.info("Progress is saved periodically. You can resume if interrupted.")
    
    cached_count = len(completed_indices)
    failed_count = len(failed_indices)
    start_time = time.time()
    last_progress_time = start_time
    
    # Process items with progress tracking
    items_to_process = [idx for idx in range(len(dataset)) if idx not in completed_indices]
    
    logger.info(f"Processing {len(items_to_process)} items (CPU encoding - this will be slow but safe)")
    
    for idx in tqdm(items_to_process, desc="Caching items", initial=cached_count, total=len(dataset)):
        item_start_time = time.time()
        item_name = f"item_{idx}"
        
        try:
            # Get item name for logging and cache file naming
            item_name = f"item_{idx}"
            if hasattr(dataset, 'items') and idx < len(dataset.items):
                item_info = dataset.items[idx]
                file_path = item_info.get("file_path", "")
                if file_path:
                    item_name = Path(file_path).stem
            
            logger.info(f"Processing {idx}/{len(dataset)}: {item_name}")
            
            # Check if already cached (double-check)
            cache_file = cache_path / f"{item_name}.pt"
            if cache_file.exists():
                logger.info(f"  Already cached, skipping")
                completed_indices.add(idx)
                cached_count += 1
                continue
            
            # Get item (this will encode and cache if not already cached)
            item = dataset[idx]
            
            # Verify cache was created (dataset should have created it)
            if cache_file.exists():
                completed_indices.add(idx)
                cached_count += 1
                item_time = time.time() - item_start_time
                logger.info(f"  ✓ Cached in {item_time:.1f}s")
            else:
                # Try to find cache file with different name (dataset might use different naming)
                cache_files = list(cache_path.glob("*.pt"))
                if len(cache_files) > cached_count:
                    # Cache was created with different name
                    completed_indices.add(idx)
                    cached_count += 1
                    item_time = time.time() - item_start_time
                    logger.info(f"  ✓ Cached in {item_time:.1f}s (cache file exists)")
                else:
                    logger.warning(f"  Cache file not created: {cache_file}")
                    failed_indices.add(idx)
                    failed_count += 1
            
            # Save progress every item (safer for crashes)
            _save_progress(progress_file, completed_indices, failed_indices)
            
            # Progress reporting every 5 items
            if cached_count % 5 == 0:
                elapsed = time.time() - start_time
                rate = cached_count / elapsed if elapsed > 0 else 0
                remaining = len(items_to_process) - (cached_count - len(completed_indices))
                eta_seconds = remaining / rate if rate > 0 else 0
                logger.info(f"Progress: {cached_count}/{len(dataset)} ({cached_count*100/len(dataset):.1f}%) | "
                          f"Rate: {rate:.2f} items/s | ETA: {eta_seconds/60:.1f} min")
            
            # Aggressive memory cleanup after each item
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            # Force garbage collection
            import gc
            gc.collect()
            
            # Small delay to prevent system stress (especially important for CPU encoding)
            time.sleep(0.1)
            
        except KeyboardInterrupt:
            logger.info("Interrupted by user. Saving progress...")
            _save_progress(progress_file, completed_indices, failed_indices)
            raise
        except Exception as e:
            logger.error(f"Failed to cache item {idx} ({item_name}): {e}")
            logger.error(traceback.format_exc())
            failed_indices.add(idx)
            failed_count += 1
            
            # Save progress on error
            _save_progress(progress_file, completed_indices, failed_indices)
            
            # Memory cleanup after error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Continue with next item
            continue
    
    # Final progress save
    _save_progress(progress_file, completed_indices, failed_indices)
    
    total_time = time.time() - start_time
    logger.info(f"Caching complete!")
    logger.info(f"  Successfully cached: {cached_count}/{len(dataset)}")
    if failed_count > 0:
        logger.warning(f"  Failed: {failed_count}/{len(dataset)}")
    logger.info(f"  Total time: {total_time/60:.1f} minutes")
    
    # Verify cache
    if cache_path.exists():
        cache_files = list(cache_path.glob("*.pt"))
        logger.info(f"Cache directory contains {len(cache_files)} cache files")
    
    logger.info("You can now run training. Cached data will be loaded automatically.")


def _save_progress(progress_file: Path, completed: set, failed: set):
    """Save progress to JSON file."""
    try:
        progress = {
            "completed": sorted(list(completed)),
            "failed": sorted(list(failed)),
            "timestamp": time.time()
        }
        with open(progress_file, 'w') as f:
            json.dump(progress, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save progress: {e}")


if __name__ == "__main__":
    main()

