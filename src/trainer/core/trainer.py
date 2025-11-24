"""
Main training loop with corruption checks and ROCm optimizations.

This is a simplified trainer that demonstrates the architecture.
In a full implementation, it would integrate with the actual WAN training code.
"""

import logging
import torch
from accelerate import Accelerator
from typing import Dict, Optional
from pathlib import Path
from tqdm import tqdm
from ..rocm.tensor_safety import validate_batch
from ..rocm.memory_manager import get_memory_manager
from ..diagnostics.health_check import get_health_monitor
from ..diagnostics.corruption_detector import get_corruption_detector
from ..diagnostics.driver_monitor import get_driver_monitor
from ..precision.fp16_handler import get_fp16_handler
from ..precision.auto_detector import get_precision_detector

logger = logging.getLogger(__name__)


class WANTrainer:
    """WAN 2.2 i2v 14B LoRA trainer with ROCm optimizations."""
    
    def __init__(self, config: Dict):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.memory_manager = get_memory_manager()
        self.health_monitor = get_health_monitor()
        self.corruption_detector = get_corruption_detector()
        self.driver_monitor = get_driver_monitor()
        self.fp16_handler = None
        
        # Initialize accelerator with auto-detected precision if needed
        mixed_precision = config.get("mixed_precision", "no")
        
        # If "auto", use precision detector to determine best precision
        if mixed_precision == "auto":
            try:
                logger.info("Auto-detecting mixed precision...")
                model_path = config.get("model_path")  # May be None, detector will handle it
                precision_detector = get_precision_detector()
                precision_config = precision_detector.get_precision_config(
                    model_path=model_path or "",
                    user_override=None
                )
                mixed_precision = precision_config.get("accelerator_mixed_precision", "no")
                logger.info(f"Auto-detected mixed precision: {mixed_precision}")
                if precision_config.get("reasoning"):
                    logger.info(f"Precision reasoning: {'; '.join(precision_config['reasoning'])}")
            except Exception as e:
                logger.warning(f"Precision auto-detection failed: {e}, defaulting to 'no'")
                logger.warning("This is non-fatal, training will continue with no mixed precision")
                mixed_precision = "no"
        
        # Validate mixed_precision value
        valid_precisions = ["no", "fp16", "bf16", "fp8"]
        if mixed_precision not in valid_precisions:
            logger.warning(f"Invalid mixed_precision '{mixed_precision}', defaulting to 'no'")
            mixed_precision = "no"
        
        # Create Accelerator
        logger.info(f"Creating Accelerator with mixed_precision={mixed_precision}")
        try:
            self.accelerator = Accelerator(
                mixed_precision=mixed_precision,
                gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
            )
            logger.info("Accelerator created successfully")
        except Exception as e:
            logger.error(f"Failed to create Accelerator: {e}", exc_info=True)
            raise
        
        # Store blocks_to_swap for later use when enabling on model
        self.blocks_to_swap = config.get("blocks_to_swap", 20)
        # Store max_steps for limiting training steps
        self.max_steps = config.get("max_steps", None)
        
        # Setup FP16 handler if needed
        if mixed_precision == "fp16":
            is_rocm = torch.version.hip is not None if hasattr(torch.version, 'hip') else False
            self.fp16_handler = get_fp16_handler(conservative_gradient_scale=is_rocm)
            # Configure scaler after accelerator is created
            # Note: scaler is created by Accelerator when mixed_precision is set
            if hasattr(self.accelerator, 'scaler') and self.accelerator.scaler is not None:
                self.fp16_handler.configure_gradient_scaler(self.accelerator, is_rocm=is_rocm)
    
    def train(self, model, dataset, optimizer, num_epochs: int = 1, start_epoch: int = 0, start_step: int = 0, checkpoint_path: Optional[Path] = None):
        """
        Main training loop.
        
        Args:
            model: WAN model with LoRA
            dataset: Training dataset
            optimizer: Optimizer
            num_epochs: Number of training epochs
            start_epoch: Starting epoch (for resume)
            start_step: Starting step (for resume)
            checkpoint_path: Path to checkpoint directory (if resuming)
        """
        # Pre-training health check
        if not self.health_monitor.pre_training_check():
            logger.error("Pre-training health check failed, aborting")
            return
        
        # Validate dataset before preparing with Accelerator
        logger.info("Validating dataset before Accelerator preparation...")
        try:
            dataset_len = len(dataset)
            logger.info(f"Dataset length: {dataset_len}")
            # Try to access first item to ensure dataset is valid
            if dataset_len > 0:
                sample_item = dataset[0]
                logger.info(f"Sample dataset item keys: {list(sample_item.keys())}")
                # Ensure all tensors are on CPU
                for key, value in sample_item.items():
                    if isinstance(value, torch.Tensor):
                        if value.device.type != 'cpu':
                            logger.warning(f"Dataset item {key} is on {value.device}, moving to CPU")
                            sample_item[key] = value.cpu()
        except Exception as e:
            logger.error(f"Dataset validation failed: {e}", exc_info=True)
            raise
        
        # Prepare model, dataset, optimizer with accelerator
        logger.info("Preparing model, optimizer, and dataset with Accelerator...")
        try:
            model, optimizer, dataset = self.accelerator.prepare(model, optimizer, dataset)
            logger.info("Accelerator preparation completed successfully")
        except Exception as e:
            logger.error(f"Accelerator preparation failed: {e}", exc_info=True)
            raise
        
        # Load checkpoint if resuming
        if checkpoint_path is not None:
            checkpoint_path_obj = Path(checkpoint_path) if not isinstance(checkpoint_path, Path) else checkpoint_path
            if checkpoint_path_obj.exists():
                logger.info(f"Resume mode: loading checkpoint from {checkpoint_path_obj}")
                try:
                    loaded_epoch, loaded_step = self.load_checkpoint(checkpoint_path_obj, model, optimizer)
                    # Use loaded values to ensure consistency
                    # When checkpoint is saved at step N, it means we completed step N
                    # So we should resume from step N+1
                    start_epoch = loaded_epoch
                    start_step = loaded_step + 1
                    logger.info(f"Checkpoint was at epoch {loaded_epoch}, step {loaded_step}")
                    logger.info(f"Resuming training from epoch {start_epoch}, step {start_step}")
                except Exception as e:
                    logger.error(f"Failed to load checkpoint: {e}", exc_info=True)
                    logger.warning("Starting from beginning instead")
                    start_epoch = 0
                    start_step = 0
            else:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path_obj}")
                logger.warning("Starting from beginning instead")
                start_epoch = 0
                start_step = 0
        elif start_epoch > 0 or start_step > 0:
            logger.warning(f"Checkpoint path not provided but start_epoch={start_epoch}, start_step={start_step}")
            logger.warning("Starting from beginning instead")
            start_epoch = 0
            start_step = 0
        
        logger.info("Starting training...")
        logger.info("Press Ctrl+C to gracefully stop training and save checkpoint")
        
        try:
            # Get dataset length for progress tracking
            dataset_len = len(dataset)
            logger.info(f"Dataset contains {dataset_len} items")
            
            # Check if max_steps is set
            if self.max_steps is not None:
                logger.info(f"Training limited to {self.max_steps} steps (quick mode)")
            
            for epoch in range(start_epoch, num_epochs):
                logger.info(f"="*60)
                logger.info(f"Epoch {epoch + 1}/{num_epochs}")
                logger.info(f"="*60)
                
                try:
                    import time
                    epoch_start_time = time.time()
                    last_batch_time = time.time()
                    
                    # Determine total steps for progress bar
                    total_steps = min(dataset_len, self.max_steps) if self.max_steps else dataset_len
                    
                    # Skip steps if resuming (only for the first epoch we're resuming)
                    initial_step = start_step if epoch == start_epoch else 0
                    if initial_step > 0:
                        logger.info(f"Resuming: skipping first {initial_step} steps in epoch {epoch + 1}")
                        logger.info(f"Will start processing from step {initial_step}")
                    
                    # Create progress bar with custom format
                    pbar = tqdm(
                        enumerate(dataset),
                        total=total_steps,
                        initial=initial_step,
                        desc=f"Epoch {epoch + 1}/{num_epochs}",
                        unit="step",
                        ncols=120,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
                        leave=True,
                    )
                    
                    losses = []
                    
                    for step, batch in pbar:
                        # Skip steps if resuming (only for the first epoch we're resuming)
                        if epoch == start_epoch and step < start_step:
                            # Skip this batch, don't process it - just continue to next iteration
                            # tqdm will automatically update the progress bar
                            continue
                        
                        # Check if we've reached max_steps
                        if self.max_steps is not None and step >= self.max_steps:
                            pbar.set_description(f"Epoch {epoch + 1}/{num_epochs} (max_steps reached)")
                            break
                        
                        batch_received_time = time.time()
                        time_since_last = batch_received_time - last_batch_time
                        if time_since_last > 5.0:
                            logger.warning(f"Delay of {time_since_last:.2f}s between batches at step {step}")
                        last_batch_time = batch_received_time
                        
                        step_start_time = time.time()
                        
                        # Check driver status periodically (every 10 steps)
                        if step % 10 == 0:
                            driver_status = self.driver_monitor.check_driver_status()
                            if driver_status.get("crash_detected"):
                                logger.error(f"GPU driver crash detected at step {step}!")
                                crash_stats = self.driver_monitor.get_crash_stats()
                                logger.error(f"Total crashes: {crash_stats['total_crashes']}")
                                suggestions = self.driver_monitor.suggest_recovery()
                                for suggestion in suggestions:
                                    logger.warning(f"  - {suggestion}")
                            elif driver_status.get("recovery_detected"):
                                logger.warning(f"GPU driver recovery detected at step {step}")
                        
                        # Check batch for corruption (fast check only)
                        is_valid, diagnostics = self.corruption_detector.check_batch(batch, step=step)
                        if not is_valid:
                            logger.error(f"Skipping corrupted batch at step {step}")
                            pbar.update(1)
                            continue
                        
                        # Training step (can be interrupted)
                        try:
                            loss = self.training_step(model, batch, optimizer, step=step)
                            step_time = time.time() - step_start_time
                            loss_value = loss.item()
                            losses.append(loss_value)
                            
                            # Calculate it/s and ETA
                            it_per_sec = 1.0 / step_time if step_time > 0 else 0
                            
                            # Update progress bar with current stats
                            avg_loss = sum(losses[-10:]) / len(losses[-10:]) if losses else loss_value  # Rolling average of last 10
                            pbar.set_postfix({
                                'loss': f'{loss_value:.4f}',
                                'avg_loss': f'{avg_loss:.4f}',
                                'it/s': f'{it_per_sec:.3f}',
                            })
                            pbar.refresh()  # Force update
                            
                        except KeyboardInterrupt:
                            pbar.close()
                            logger.info(f"\nTraining interrupted at epoch {epoch + 1}, step {step + 1}")
                            raise
                        
                        # Check model output for corruption
                        if torch.isnan(loss) or torch.isinf(loss):
                            logger.error(f"NaN/Inf loss at step {step + 1}, skipping")
                            pbar.update(1)
                            continue
                        
                        # Periodic health monitoring
                        self.health_monitor.monitor_during_training(step, interval=100)
                        
                        # Periodic memory cleanup (more frequent for large sequences)
                        if step % 10 == 0:
                            self.memory_manager.cleanup_memory()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    
                    # Close progress bar
                    pbar.close()
                    
                    # Epoch summary
                    epoch_time = time.time() - epoch_start_time
                    epoch_minutes = epoch_time / 60
                    avg_it_per_sec = len(losses) / epoch_time if epoch_time > 0 and losses else 0
                    avg_loss = sum(losses) / len(losses) if losses else 0.0
                    logger.info(f"="*60)
                    logger.info(f"Epoch {epoch + 1}/{num_epochs} completed in {epoch_minutes:.1f}m ({epoch_time:.1f}s)")
                    logger.info(f"Average speed: {avg_it_per_sec:.3f} it/s")
                    logger.info(f"Average loss: {avg_loss:.4f}")
                    logger.info(f"="*60)
                except KeyboardInterrupt:
                    logger.info(f"\nTraining interrupted during epoch {epoch + 1}")
                    raise
        
        except KeyboardInterrupt:
            logger.info("\n" + "="*60)
            logger.info("Training interrupted by user (Ctrl+C)")
            logger.info("Saving checkpoint before exit...")
            # Save checkpoint at interruption point
            try:
                self.save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch if 'epoch' in locals() else 0,
                    step=step if 'step' in locals() else 0,
                    output_dir=self.config.get("output_dir", "./output"),
                )
                logger.info("Checkpoint saved successfully")
            except Exception as e:
                logger.error(f"Failed to save checkpoint: {e}")
            logger.info("="*60)
            raise  # Re-raise to exit
        
        logger.info("Training complete")
    
    def find_latest_checkpoint(self, output_dir: str) -> Optional[tuple[Path, int, int]]:
        """
        Find the latest checkpoint in the output directory.
        
        Args:
            output_dir: Directory to search for checkpoints
            
        Returns:
            Tuple of (checkpoint_path, epoch, step) or None if no checkpoint found
        """
        from pathlib import Path
        import re
        
        output_path = Path(output_dir)
        if not output_path.exists():
            return None
        
        # Pattern: checkpoint-epoch-{epoch}-step-{step}
        pattern = re.compile(r"checkpoint-epoch-(\d+)-step-(\d+)")
        
        checkpoints = []
        for checkpoint_dir in output_path.iterdir():
            if not checkpoint_dir.is_dir():
                continue
            
            match = pattern.match(checkpoint_dir.name)
            if match:
                epoch = int(match.group(1))
                step = int(match.group(2))
                # Check if checkpoint files exist (need both model and optimizer)
                has_model = (checkpoint_dir / "model.safetensors").exists() or (checkpoint_dir / "pytorch_model.bin").exists()
                has_optimizer = (checkpoint_dir / "optimizer.bin").exists() or (checkpoint_dir / "optimizer.pt").exists()
                if has_model and has_optimizer:
                    checkpoints.append((checkpoint_dir, epoch, step))
                else:
                    logger.debug(f"Skipping incomplete checkpoint {checkpoint_dir.name}: model={has_model}, optimizer={has_optimizer}")
        
        if not checkpoints:
            return None
        
        # Sort by epoch, then step (descending)
        checkpoints.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return checkpoints[0]
    
    def load_checkpoint(self, checkpoint_path: Path, model, optimizer) -> tuple[int, int]:
        """
        Load checkpoint state.
        
        Args:
            checkpoint_path: Path to checkpoint directory
            model: Model to load state into
            optimizer: Optimizer to load state into
            
        Returns:
            Tuple of (epoch, step) from checkpoint
        """
        import re
        
        # Parse epoch and step from checkpoint path
        # Handle both Path objects and strings
        checkpoint_name = checkpoint_path.name if isinstance(checkpoint_path, Path) else Path(checkpoint_path).name
        pattern = re.compile(r"checkpoint-epoch-(\d+)-step-(\d+)")
        match = pattern.match(checkpoint_name)
        if not match:
            raise ValueError(f"Invalid checkpoint path format: {checkpoint_path}")
        
        epoch = int(match.group(1))
        step = int(match.group(2))
        
        try:
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            logger.info(f"Checkpoint contains: epoch {epoch}, step {step}")
            
            # Verify checkpoint files exist before loading
            has_model = (checkpoint_path / "model.safetensors").exists() or (checkpoint_path / "pytorch_model.bin").exists()
            has_optimizer = (checkpoint_path / "optimizer.bin").exists() or (checkpoint_path / "optimizer.pt").exists()
            
            if not has_model:
                raise FileNotFoundError(f"Model file not found in checkpoint: {checkpoint_path}")
            if not has_optimizer:
                raise FileNotFoundError(f"Optimizer file not found in checkpoint: {checkpoint_path}")
            
            logger.info("Checkpoint files verified, loading state...")
            
            # Load state using accelerator
            self.accelerator.load_state(str(checkpoint_path))
            
            logger.info(f"Checkpoint loaded successfully")
            return epoch, step
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}", exc_info=True)
            raise
    
    def save_checkpoint(self, model, optimizer, epoch: int, step: int, output_dir: str):
        """
        Save training checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            step: Current step
            output_dir: Directory to save checkpoint
        """
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save using accelerator's save method
        checkpoint_path = output_path / f"checkpoint-epoch-{epoch}-step-{step}"
        checkpoint_path.mkdir(exist_ok=True)
        
        try:
            self.accelerator.save_state(str(checkpoint_path))
            logger.info(f"Saved checkpoint to {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
            raise
    
    def training_step(self, model, batch: Dict, optimizer, step: int = 0) -> torch.Tensor:
        """
        Single training step.
        
        Args:
            model: Model to train
            batch: Training batch
            optimizer: Optimizer
            step: Current training step (for logging)
        
        Returns:
            Loss value
        """
        import time
        step_start = time.time()
        
        # Memory cleanup before data transfer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Move batch to device (with safety checks)
        transfer_start = time.time()
        device = self.accelerator.device
        batch_gpu = {}
        
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                # Use safe transfer
                from ..rocm.tensor_safety import TensorSafetyChecker
                gpu_tensor, success, error = TensorSafetyChecker.safe_transfer(
                    value, device, name=key
                )
                if not success:
                    logger.error(f"Failed to transfer {key}: {error}")
                    raise RuntimeError(f"Tensor transfer failed: {error}")
                batch_gpu[key] = gpu_tensor
            else:
                batch_gpu[key] = value
        
        transfer_time = time.time() - transfer_start
        if transfer_time > 5.0:
            logger.warning(f"Tensor transfer took {transfer_time:.2f}s")
        
        # Forward pass
        # WanModel.forward() expects: x, t, context, seq_len, clip_fea=None, y=None
        # For i2v mode: in_dim=36, so x (16 channels) + y (20 channels) = 36 total
        # batch_gpu contains: latents, prompt_embeds, clip_features, caption
        
        # Get model dtype first to ensure all tensors match model weights
        # T5 outputs BFloat16, VAE outputs Float32, but model weights are FP16
        base_model = model
        if hasattr(model, 'base_model'):
            base_model = model.base_model.model if hasattr(model.base_model, 'model') else model.base_model
        elif hasattr(model, 'get_base_model'):
            base_model = model.get_base_model()
        
        # Get expected dtype from model's text_embedding layer
        # text_embedding is a Sequential with Linear layers, so we need to access the first Linear
        model_dtype = None
        if hasattr(base_model, 'text_embedding'):
            # text_embedding is nn.Sequential(nn.Linear(...), nn.GELU(...), nn.Linear(...))
            # Access the first Linear layer
            if isinstance(base_model.text_embedding, torch.nn.Sequential):
                for module in base_model.text_embedding:
                    if isinstance(module, torch.nn.Linear) and hasattr(module, 'weight'):
                        model_dtype = module.weight.dtype
                        break
            elif hasattr(base_model.text_embedding, 'weight'):
                # Fallback: if it's not Sequential, try direct access
                model_dtype = base_model.text_embedding.weight.dtype
        
        if model_dtype is None:
            # Fallback: assume FP16 for WAN 2.2 models
            model_dtype = torch.float16
            logger.warning("Could not detect model dtype, defaulting to FP16")
        else:
            logger.debug(f"Detected model dtype: {model_dtype}")
        
        # Get latents: [C, F, H, W] or [C, 1, H, W] for images
        latents = batch_gpu["latents"]  # [C, F, H, W] or [C, 1, H, W], C=16
        
        # Convert latents to model dtype (VAE outputs float32, but model needs float16)
        if latents.dtype != model_dtype:
            logger.debug(f"Converting latents from {latents.dtype} to {model_dtype}")
            latents = latents.to(dtype=model_dtype)
        
        # For i2v training:
        # - x: noise latents for the video we're generating [16, F, H, W]
        # - y: conditional image latents [20, 1, H, W] (model expects 20 channels)
        # - The model concatenates: torch.cat([x, y], dim=0) -> [36, F, H, W]
        
        # Generate noise latents (x) - random noise for diffusion training
        # x should have shape [16, F, H, W] where F is number of frames
        if latents.dim() == 4:
            # [C, F, H, W] or [C, 1, H, W]
            c, f, h, w = latents.shape
            # Use model_dtype for noise latents to match model weights
            x_noise = torch.randn(16, f, h, w, device=latents.device, dtype=model_dtype)
        else:
            raise ValueError(f"Unexpected latents shape: {latents.shape}")
        x = [x_noise]  # Noise latents [16, F, H, W]
        
        # Store noise in batch for loss computation (diffusion models predict noise)
        batch_gpu["noise"] = x_noise
        
        # Conditional image latents (y) - pad from 16 to 20 channels
        # Model expects 20 channels for conditional image
        if latents.shape[0] == 16:
            # Pad with zeros or duplicate channels to get 20 channels
            # Use model_dtype for y_padded to match model weights
            y_padded = torch.zeros(20, latents.shape[1], latents.shape[2], latents.shape[3], 
                                 device=latents.device, dtype=model_dtype)
            y_padded[:16] = latents  # Copy original 16 channels (already converted to model_dtype)
            # Option 2: Duplicate some channels (use first 4 channels again)
            y_padded[16:20] = latents[:4]  # Duplicate first 4 channels
        else:
            raise ValueError(f"Unexpected latents channel count: {latents.shape[0]}, expected 16")
        
        y = [y_padded]  # Conditional image latents [20, 1, H, W]
        
        t = torch.randint(0, 1000, (1,), device=self.accelerator.device, dtype=torch.long)  # Random timestep for training
        
        # Get prompt embeddings and convert to model dtype
        prompt_embeds = batch_gpu["prompt_embeds"]  # [actual_seq_len, hidden_dim]
        
        # Convert prompt_embeds to match model dtype (T5 outputs BFloat16, but model needs FP16)
        if prompt_embeds.dtype != model_dtype:
            logger.debug(f"Converting prompt_embeds from {prompt_embeds.dtype} to {model_dtype}")
            prompt_embeds = prompt_embeds.to(dtype=model_dtype)
        
        context = [prompt_embeds]  # List of [actual_seq_len, hidden_dim] tensors
        clip_fea = batch_gpu.get("clip_features")  # Optional [257, 1280] tensor
        if clip_fea is not None:
            clip_fea = clip_fea.unsqueeze(0)  # Add batch dimension: [1, 257, 1280]
            # Also convert clip_features to match model dtype if needed
            if clip_fea.dtype != model_dtype:
                logger.debug(f"Converting clip_features from {clip_fea.dtype} to {model_dtype}")
                clip_fea = clip_fea.to(dtype=model_dtype)
        
        # PEFT wraps the model and tries to intercept forward calls with HuggingFace-style args
        # We need to access the base model or call forward directly
        # Check if model is wrapped by PEFT (base_model already extracted above for dtype check)
        
        # seq_len should be the maximum sequence length for video latents (not text)
        # After patch embedding with patch_size=(1,2,2), sequence length = F * (H/2) * (W/2)
        # The model uses this to pad/check the video latent sequence length
        # Get patch_size from model and compute max sequence length
        patch_size = getattr(base_model, 'patch_size', (1, 2, 2))
        max_seq_len_from_latents = f * (h // patch_size[1]) * (w // patch_size[2])
        seq_len = max_seq_len_from_latents  # Use computed max sequence length from latents
        
        # Memory cleanup before forward pass (critical for large sequences)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Log memory usage before forward pass
            device = self.accelerator.device
            allocated = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            free = (torch.cuda.get_device_properties(device).total_memory - torch.cuda.memory_reserved(device)) / 1024**3
            logger.debug(f"Memory before forward: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB, free={free:.2f}GB, seq_len={seq_len}")
        
        try:
            forward_start = time.time()
            with self.accelerator.autocast():
                # Call forward directly on base model to bypass PEFT's HuggingFace-style wrapper
                # For i2v mode, provide y (conditional image latents)
                output = base_model.forward(x, t, context, seq_len, clip_fea=clip_fea, y=y)
            
            forward_time = time.time() - forward_start
            if forward_time > 10.0:
                logger.warning(f"Forward pass took {forward_time:.2f}s")
            
            # Check output for corruption
            check_start = time.time()
            # WanModel returns a list of tensors
            if isinstance(output, list) and len(output) > 0:
                self.corruption_detector.check_model_output(output[0], "model_output")
            elif isinstance(output, torch.Tensor):
                self.corruption_detector.check_model_output(output, "model_output")
            
            # CRITICAL: Convert model output to float32 BEFORE loss computation
            # This ensures the loss computation graph uses float32, not float16
            # The .float() call preserves gradients but changes dtype for the computation
            if isinstance(output, list):
                # Convert each tensor in the list to float32
                output_f32 = [o.float() if o.dtype != torch.float32 else o for o in output]
            else:
                output_f32 = output.float() if output.dtype != torch.float32 else output
            
            # Also ensure noise target is float32
            batch_gpu_f32 = batch_gpu.copy()
            if "noise" in batch_gpu_f32 and isinstance(batch_gpu_f32["noise"], torch.Tensor):
                if batch_gpu_f32["noise"].dtype != torch.float32:
                    batch_gpu_f32["noise"] = batch_gpu_f32["noise"].float()
            
            # Compute loss with float32 inputs (outside autocast context)
            # This ensures the entire loss computation uses float32
            loss = self.compute_loss(output_f32, batch_gpu_f32)
            
            # Double-check loss is float32
            if loss.dtype != torch.float32:
                loss = loss.float()
            check_time = time.time() - check_start
            if check_time > 5.0:
                logger.warning(f"Loss computation took {check_time:.2f}s")
            
            # Backward pass
            backward_start = time.time()
            # Accelerator handles scaling automatically for mixed precision
            # Loss must be float32 for backward pass
            self.accelerator.backward(loss)
            backward_time = time.time() - backward_start
            if backward_time > 10.0:
                logger.warning(f"Backward pass took {backward_time:.2f}s")
            
            # Optimizer step
            optimizer_start = time.time()
            # Accelerator handles scaler.step() automatically if using mixed precision
            if self.accelerator.sync_gradients:
                optimizer.step()
            optimizer.zero_grad()
            optimizer_time = time.time() - optimizer_start
            if optimizer_time > 5.0:
                logger.warning(f"Optimizer step took {optimizer_time:.2f}s")
            
            # Synchronize for ROCm stability
            sync_start = time.time()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sync_time = time.time() - sync_start
            if sync_time > 5.0:
                logger.warning(f"GPU sync took {sync_time:.2f}s")
            
            step_total = time.time() - step_start
            # Only log detailed breakdown if step is slow or every 10 steps
            if step_total > 10.0 or (hasattr(self, '_last_logged_step') and (step - getattr(self, '_last_logged_step', -10)) >= 10):
                logger.debug(f"Step breakdown: transfer={transfer_time:.2f}s, forward={forward_time:.2f}s, loss={check_time:.2f}s, backward={backward_time:.2f}s, optimizer={optimizer_time:.2f}s, sync={sync_time:.2f}s, total={step_total:.2f}s")
                self._last_logged_step = step
            
            # Memory cleanup after backward pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return loss
        except KeyboardInterrupt:
            # Allow interruption during forward/backward pass
            logger.info("Training step interrupted by user")
            raise
    
    def compute_loss(self, output, batch: Dict) -> torch.Tensor:
        """
        Compute training loss for WAN model.
        
        Args:
            output: Model output - can be a list of tensors (from WanModel) or a single tensor
            batch: Training batch with target noise/latents
        
        Returns:
            Loss tensor (scalar)
        """
        # WanModel.forward() returns a list of tensors, one per batch item
        # Extract the first element for single-item batches
        if isinstance(output, list):
            if len(output) == 0:
                raise ValueError("Model output is an empty list")
            output = output[0]  # Take first element for single-item batch
        
        # Convert output to float32 for loss computation (required for backward pass)
        # Even with mixed precision, loss computation should be in float32
        if output.dtype != torch.float32:
            output = output.float()
        
        # For diffusion models, the target is the noise that was added
        # The model predicts the noise, so we compare against the noise
        target = batch.get("target")
        
        if target is None:
            # For diffusion training, target should be the noise (x_noise)
            # This is stored in batch during training_step
            target = batch.get("noise")
        
        if target is None:
            # Fallback: use zeros (shouldn't happen in real training)
            logger.warning("No target found in batch, using zeros")
            target = torch.zeros_like(output)
        
        # Convert target to float32 for loss computation
        if target.dtype != torch.float32:
            target = target.float()
        
        # Ensure target matches output shape
        if target.shape != output.shape:
            logger.warning(
                f"Target shape {target.shape} doesn't match output shape {output.shape}, "
                "attempting to reshape"
            )
            # Try to reshape or crop to match
            if target.numel() == output.numel():
                target = target.view(output.shape)
            else:
                # Use MSE on flattened tensors as fallback
                target_flat = target.flatten()
                output_flat = output.flatten()
                min_len = min(len(target_flat), len(output_flat))
                target_flat = target_flat[:min_len]
                output_flat = output_flat[:min_len]
                loss = torch.nn.functional.mse_loss(output_flat, target_flat)
                # Loss should already be float32 since inputs are float32
                return loss
        
        # Compute MSE loss (both inputs are now float32)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Loss should be float32 since both inputs are float32
        # But double-check to be safe
        if loss.dtype != torch.float32:
            loss = loss.float()
        
        return loss


