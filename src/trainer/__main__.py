"""
Main entry point for WAN i2v trainer.

Usage:
    python -m trainer --config configs/wan_i2v_14b.toml
"""

import argparse
import logging
import sys
from pathlib import Path

import sys
from pathlib import Path

# Add src to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.config import load_config
from trainer.core.model_loader import WANModelLoader, get_model_loader
from trainer.core.lora import WANLoRANetwork, create_lora_network
from trainer.core.dataset import WANDataset, create_dataset
from trainer.core.trainer import WANTrainer

# Try to import encoder (optional)
try:
    from trainer.core.encoders import WAN22I2VEncoder, create_encoder
    ENCODER_AVAILABLE = True
except ImportError:
    ENCODER_AVAILABLE = False
    WAN22I2VEncoder = None
    create_encoder = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="WAN i2v 14B LoRA Training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration TOML file"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints (overrides config)"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick validation mode: train on 10 images for 100 steps"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest checkpoint in output directory"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Get model configuration
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    dataset_config = config.get("dataset", {})
    output_config = config.get("output", {})
    
    # Load dataset.toml if specified
    dataset_toml_path = dataset_config.get("dataset_config")
    if dataset_toml_path:
        try:
            dataset_toml = load_config(dataset_toml_path)
            # Extract first dataset entry (parent project format uses [[datasets]] array)
            if "datasets" in dataset_toml and len(dataset_toml["datasets"]) > 0:
                ds_entry = dataset_toml["datasets"][0]
                # Merge dataset.toml values into dataset_config (dataset_config takes precedence)
                if "data_dir" not in dataset_config:
                    dataset_config["data_dir"] = ds_entry.get("image_directory", "./data")
                if "resolution" not in dataset_config:
                    dataset_config["resolution"] = ds_entry.get("resolution", [720, 1280])
                if "enable_bucket" not in dataset_config:
                    dataset_config["enable_bucket"] = ds_entry.get("enable_bucket", True)
                if "bucket_no_upscale" not in dataset_config:
                    dataset_config["bucket_no_upscale"] = ds_entry.get("bucket_no_upscale", True)
                logger.info(f"Loaded dataset configuration from {dataset_toml_path}")
        except Exception as e:
            logger.warning(f"Failed to load dataset.toml from {dataset_toml_path}: {e}")
            logger.warning("Using dataset configuration from main config file")
    
    # Determine output directory
    output_dir = args.output_dir or output_config.get("output_dir", "./output")
    output_name = output_config.get("output_name", "wan_i2v_14b_lora")
    
    logger.info("Initializing training components...")
    
    # Load model (only low noise for speed)
    loader = get_model_loader()
    try:
        high_noise_path = model_config.get("dit_high_noise_path")
        # Skip high noise model if empty string or None for faster testing
        if not high_noise_path or high_noise_path.strip() == "":
            high_noise_path = None
            logger.info("Skipping high noise model for faster testing")
        
        models = loader.load_model(
            model_path=model_config.get("dit_path"),
            high_noise_path=high_noise_path,
            device=None,  # Auto-detect
            dtype=None,  # Auto-detect
            timestep_boundary=model_config.get("timestep_boundary", 0.900),
        )
    except ImportError as e:
        logger.error(f"Failed to load WAN model: {e}")
        logger.error("\nTo use WAN model loading, you need to:")
        logger.error("1. Install the parent project (musubi-tuner) or")
        logger.error("2. Add the parent project's src directory to PYTHONPATH")
        logger.error("\nExample:")
        logger.error("  $env:PYTHONPATH = 'C:\\path\\to\\musubi-tuner\\src;$env:PYTHONPATH'")
        sys.exit(1)
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        logger.error(f"Please ensure model files exist at the paths specified in {args.config}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Apply LoRA to low noise model
    model = models["low_noise"]
    
    # Enable gradient checkpointing to reduce memory usage (critical for large models)
    enable_gc = training_config.get("gradient_checkpointing", True)
    if enable_gc:
        logger.info("Enabling gradient checkpointing to reduce memory usage...")
        model.enable_gradient_checkpointing(activation_cpu_offloading=False)
        logger.info("Gradient checkpointing enabled")
    
    # Enable block swap if configured (for memory optimization)
    # Must be enabled before LoRA is applied
    blocks_to_swap = training_config.get("blocks_to_swap", 20)
    if blocks_to_swap and blocks_to_swap > 0:
        logger.info(f"Enabling block swap with {blocks_to_swap} blocks...")
        device = models["device"]
        # Block swap supports backward pass for training
        model.enable_block_swap(
            blocks_to_swap=blocks_to_swap,
            device=device,
            supports_backward=True,
            use_pinned_memory=False,  # Pinned memory can cause issues on ROCm
        )
        # Set to training mode (supports backward pass)
        model.switch_block_swap_for_training()
        logger.info("Block swap enabled for training")
    
    lora_network = create_lora_network(
        model=model,
        rank=training_config.get("network_dim", 32),
        alpha=training_config.get("network_alpha", 32.0),
    )
    lora_network.apply_lora()
    
    # Create encoder for dataset (optional, will use placeholders if not available)
    encoder = None
    if ENCODER_AVAILABLE:
        vae_path = model_config.get("vae_path")
        t5_path = model_config.get("t5_path")
        clip_path = model_config.get("clip_path")  # Optional
        
        if vae_path and t5_path:
            try:
                logger.info("Creating WAN 2.2 i2v encoder...")
                encoder = create_encoder(
                    vae_path=vae_path,
                    t5_path=t5_path,
                    clip_path=clip_path,
                    device=models["device"],
                    use_cpu_fallback=True,  # Use CPU for encoders to save GPU memory (recommended for ROCm)
                )
                logger.info("Encoder created successfully")
            except Exception as e:
                logger.warning(f"Failed to create encoder: {e}")
                logger.warning("Will use placeholder tensors for dataset")
                encoder = None
        else:
            logger.warning("VAE or T5 path not provided in config. Will use placeholder tensors.")
    else:
        logger.warning("Encoder not available (parent project not in path). Will use placeholder tensors.")
    
    # Create dataset (limit to 10 items for quick mode)
    max_items = 10 if args.quick else None
    if args.quick:
        logger.info("Quick mode enabled: limiting dataset to 10 items")
    dataset = create_dataset(
        data_dir=dataset_config.get("data_dir", "./data"),
        cache_dir=dataset_config.get("cache_dir"),
        resolution=tuple(dataset_config.get("resolution", [720, 1280])),
        encoder=encoder,
        max_items=max_items,
    )
    
    # Create trainer
    logger.info("Creating trainer...")
    # In quick mode, skip auto-detection to avoid potential crashes
    mixed_precision = training_config.get("mixed_precision", "auto")
    if args.quick and mixed_precision == "auto":
        logger.info("Quick mode: skipping precision auto-detection, using 'no' (FP32)")
        mixed_precision = "no"
    
    trainer_config = {
        "mixed_precision": mixed_precision,
        "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps", 1),
        "learning_rate": training_config.get("learning_rate", 1.0e-4),
        "optimizer_type": training_config.get("optimizer_type", "AdamW"),
        "save_every_n_epochs": training_config.get("save_every_n_epochs", 1),
        "output_dir": output_dir,
        "output_name": output_name,
        "model_path": model_config.get("dit_path"),
        "blocks_to_swap": training_config.get("blocks_to_swap", 20),
        "max_steps": 100 if args.quick else None,  # Limit to 100 steps in quick mode
    }
    try:
        logger.info("Initializing WANTrainer...")
        trainer = WANTrainer(trainer_config)
        logger.info("Trainer initialized successfully")
    except Exception as e:
        logger.error(f"Failed to create trainer: {e}", exc_info=True)
        raise
    
    # Create optimizer
    import torch.optim as optim
    optimizer = optim.AdamW(
        lora_network.get_trainable_params(),
        lr=trainer_config["learning_rate"]
    )
    
    # Check for resume
    resume_epoch = 0
    resume_step = 0
    checkpoint_path = None
    if args.resume:
        logger.info("Resume mode enabled: searching for latest checkpoint...")
        try:
            checkpoint_info = trainer.find_latest_checkpoint(output_dir)
            if checkpoint_info:
                checkpoint_path, checkpoint_epoch, checkpoint_step = checkpoint_info
                logger.info(f"Found checkpoint: {checkpoint_path}")
                logger.info(f"  Epoch: {checkpoint_epoch}, Step: {checkpoint_step}")
                resume_epoch = checkpoint_epoch
                resume_step = checkpoint_step
            else:
                logger.warning("No checkpoint found in output directory, starting from beginning")
        except Exception as e:
            logger.error(f"Error searching for checkpoint: {e}")
            logger.warning("Starting from beginning instead")
            resume_epoch = 0
            resume_step = 0
            checkpoint_path = None
    
    # Start training
    logger.info("Starting training...")
    num_epochs = training_config.get("max_train_epochs", 1)
    
    try:
        trainer.train(
            model=lora_network.model,
            dataset=dataset,
            optimizer=optimizer,
            num_epochs=num_epochs,
            start_epoch=resume_epoch,
            start_step=resume_step,
            checkpoint_path=checkpoint_path,
        )
        
        # Save final checkpoint (only if training completed normally)
        logger.info("Saving final checkpoint...")
        trainer.save_checkpoint(
            model=lora_network.model,
            optimizer=optimizer,
            epoch=num_epochs,
            step=0,
            output_dir=output_dir,
        )
        
        # Save LoRA weights
        lora_output_path = Path(output_dir) / f"{output_name}.safetensors"
        logger.info(f"Saving LoRA weights to {lora_output_path}")
        lora_network.save_weights(str(lora_output_path))
        
        logger.info("Training complete!")
    
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        logger.info("Checkpoint should have been saved during interruption")
        sys.exit(0)  # Exit gracefully


if __name__ == "__main__":
    main()

