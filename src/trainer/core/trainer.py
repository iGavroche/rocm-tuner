"""
Main training loop with corruption checks and ROCm optimizations.

This is a simplified trainer that demonstrates the architecture.
In a full implementation, it would integrate with the actual WAN training code.
"""

import logging
import torch
from pathlib import Path
from tqdm import tqdm
from accelerate import Accelerator
from typing import Dict, Optional
from ..rocm.tensor_safety import validate_batch
from ..rocm.memory_manager import get_memory_manager
from ..diagnostics.health_check import get_health_monitor
from ..diagnostics.corruption_detector import get_corruption_detector
from ..diagnostics.driver_monitor import get_driver_monitor
from ..precision.fp16_handler import get_fp16_handler
from ..precision.auto_detector import get_precision_detector
from ..sampling import run_sampling_at_checkpoint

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
        # Setup driver monitor with log file
        output_dir = config.get("output_dir", "./output")
        log_file = str(Path(output_dir) / "driver_crashes.log")
        self.driver_monitor = get_driver_monitor(check_interval=0.5, log_file=log_file)  # Check every 0.5s
        self.fp16_handler = None
        
        # Initialize accelerator with auto-detected precision if needed
        mixed_precision = config.get("mixed_precision", "no")
        
        # If "auto", use precision detector to determine best precision
        if mixed_precision == "auto":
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
        
        # Validate mixed_precision value
        valid_precisions = ["no", "fp16", "bf16", "fp8"]
        if mixed_precision not in valid_precisions:
            logger.warning(f"Invalid mixed_precision '{mixed_precision}', defaulting to 'no'")
            mixed_precision = "no"
        
        self.accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=config.get("gradient_accumulation_steps", 1),
        )
        
        # Setup FP16 handler if needed
        if mixed_precision == "fp16":
            is_rocm = torch.version.hip is not None if hasattr(torch.version, 'hip') else False
            self.fp16_handler = get_fp16_handler(conservative_gradient_scale=is_rocm)
            # Configure scaler after accelerator is created
            # Note: scaler is created by Accelerator when mixed_precision is set
            if hasattr(self.accelerator, 'scaler') and self.accelerator.scaler is not None:
                self.fp16_handler.configure_gradient_scaler(self.accelerator, is_rocm=is_rocm)
    
    def train(self, model, dataset, optimizer, num_epochs: int = 1):
        """
        Main training loop.
        
        Args:
            model: WAN model with LoRA
            dataset: Training dataset
            optimizer: Optimizer
            num_epochs: Number of training epochs
        """
        # Pre-training health check
        if not self.health_monitor.pre_training_check():
            logger.error("Pre-training health check failed, aborting")
            return
        
        # Prepare model, dataset, optimizer with accelerator
        model, optimizer, dataset = self.accelerator.prepare(model, optimizer, dataset)
        
        tqdm.write("Starting training...")
        tqdm.write("Press Ctrl+C to gracefully stop training and save checkpoint")
        
        try:
            # Get dataset length for progress tracking
            dataset_len = len(dataset)
            tqdm.write(f"Dataset contains {dataset_len} items")
            
            for epoch in range(num_epochs):
                tqdm.write(f"\n{'='*60}")
                tqdm.write(f"Epoch {epoch + 1}/{num_epochs}")
                tqdm.write(f"{'='*60}")
                
                try:
                    import time
                    epoch_start_time = time.time()
                    last_batch_time = time.time()
                    
                    # Create progress bar for this epoch
                    pbar = tqdm(
                        enumerate(dataset),
                        total=dataset_len,
                        desc=f"Epoch {epoch + 1}/{num_epochs}",
                        unit="step",
                        leave=True,
                        ncols=120,
                        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
                    )
                    
                    for step, batch in pbar:
                        batch_received_time = time.time()
                        time_since_last = batch_received_time - last_batch_time
                        if time_since_last > 5.0:
                            tqdm.write(f"⚠ Delay of {time_since_last:.2f}s between batches at step {step}")
                        last_batch_time = batch_received_time
                        
                        step_start_time = time.time()
                        
                        # Check batch for corruption (fast check only)
                        is_valid, diagnostics = self.corruption_detector.check_batch(batch, step=step)
                        if not is_valid:
                            tqdm.write(f"❌ Skipping corrupted batch at step {step}")
                            pbar.update(1)
                            continue
                        
                        # Training step (can be interrupted)
                        try:
                            loss = self.training_step(model, batch, optimizer)
                            step_time = time.time() - step_start_time
                            
                            # Calculate it/s and ETA
                            it_per_sec = 1.0 / step_time if step_time > 0 else 0
                            
                            # Update progress bar with current metrics
                            pbar.set_postfix({
                                'loss': f'{loss.item():.4f}',
                                'it/s': f'{it_per_sec:.3f}',
                                'time': f'{step_time:.2f}s'
                            })
                            
                        except KeyboardInterrupt:
                            tqdm.write(f"\n⚠ Training interrupted at epoch {epoch + 1}, step {step + 1}")
                            pbar.close()
                            raise
                        
                        # Check model output for corruption
                        if torch.isnan(loss) or torch.isinf(loss):
                            tqdm.write(f"❌ NaN/Inf loss at step {step + 1}, skipping")
                            pbar.update(1)
                            continue
                        
                        # Periodic health monitoring
                        self.health_monitor.monitor_during_training(step, interval=100)
                        
                        # Periodic driver status check (every 10 steps)
                        if step % 10 == 0:
                            driver_status = self.driver_monitor.check_driver_status()
                            if driver_status.get("is_crashed"):
                                tqdm.write(f"🚨 [DRIVER CRASH] Driver crashed at step {step}: {driver_status.get('message')}")
                            elif driver_status.get("is_recovered"):
                                tqdm.write(f"✅ [DRIVER RECOVERY] Driver recovered at step {step}")
                        
                        # Periodic memory cleanup (more frequent for large sequences)
                        if step % 10 == 0:
                            self.memory_manager.cleanup_memory()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    
                    # Close progress bar for this epoch
                    pbar.close()
                    
                    # Epoch summary
                    epoch_time = time.time() - epoch_start_time
                    epoch_minutes = epoch_time / 60
                    avg_it_per_sec = dataset_len / epoch_time if epoch_time > 0 else 0
                    tqdm.write(f"\n{'='*60}")
                    tqdm.write(f"✓ Epoch {epoch + 1}/{num_epochs} completed in {epoch_minutes:.1f}m ({epoch_time:.1f}s)")
                    tqdm.write(f"  Average speed: {avg_it_per_sec:.3f} it/s")
                    tqdm.write(f"{'='*60}")
                    
                    # Run sampling after epoch if checkpoint was saved
                    save_every_n_epochs = self.config.get("save_every_n_epochs", 1)
                    if (epoch + 1) % save_every_n_epochs == 0:
                        try:
                            output_dir = self.config.get("output_dir", "./output")
                            self._run_sampling_after_checkpoint(epoch + 1, model, output_dir)
                        except Exception as e:
                            tqdm.write(f"❌ Sampling failed after epoch {epoch + 1}: {e}")
                            import traceback
                            traceback.print_exc()
                            # Don't fail training if sampling fails
                except KeyboardInterrupt:
                    tqdm.write(f"\n⚠ Training interrupted during epoch {epoch + 1}")
                    raise
        
        except KeyboardInterrupt:
            tqdm.write("\n" + "="*60)
            tqdm.write("⚠ Training interrupted by user (Ctrl+C)")
            tqdm.write("Saving checkpoint before exit...")
            # Save checkpoint at interruption point
            try:
                self.save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch if 'epoch' in locals() else 0,
                    step=step if 'step' in locals() else 0,
                    output_dir=self.config.get("output_dir", "./output"),
                )
                tqdm.write("✓ Checkpoint saved successfully")
            except Exception as e:
                tqdm.write(f"❌ Failed to save checkpoint: {e}")
            tqdm.write("="*60)
            raise  # Re-raise to exit
        
        tqdm.write("\n✓ Training complete")
        
        # Log driver monitoring summary
        self.driver_monitor.log_summary()
    
    def _run_sampling_after_checkpoint(self, epoch: int, model, output_dir: str):
        """
        Run sampling after a checkpoint is saved.
        
        Args:
            epoch: Current epoch number
            model: Trained model
            output_dir: Output directory
        """
        tqdm.write(f"\n{'='*60}")
        tqdm.write(f"Running sampling after epoch {epoch} checkpoint")
        tqdm.write(f"{'='*60}")
        
        # Find the latest checkpoint
        checkpoint_dir = Path(output_dir) / f"checkpoint-epoch-{epoch}-step-0"
        if not checkpoint_dir.exists():
            tqdm.write(f"⚠ Checkpoint directory not found: {checkpoint_dir}")
            return
        
        # Get config path from trainer config
        config_path = self.config.get("config_path")
        if not config_path:
            tqdm.write("⚠ Config path not available, skipping sampling")
            return
        
        # Run sampling
        try:
            run_sampling_at_checkpoint(
                checkpoint_path=str(checkpoint_dir),
                config_path=config_path,
                output_dir=output_dir,
                prompts=None,  # Use default prompts
                num_frames=61,
                fps=12,
                resolution=(256, 320),
                num_steps=50
            )
            tqdm.write("✓ Sampling completed successfully")
        except Exception as e:
            tqdm.write(f"❌ Sampling failed: {e}")
            import traceback
            traceback.print_exc()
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
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save using accelerator's save method
        checkpoint_path = output_path / f"checkpoint-epoch-{epoch}-step-{step}"
        checkpoint_path.mkdir(exist_ok=True)
        
        try:
            self.accelerator.save_state(str(checkpoint_path))
            tqdm.write(f"✓ Saved checkpoint to {checkpoint_path}")
        except Exception as e:
            tqdm.write(f"❌ Failed to save checkpoint: {e}")
            raise
    
    def training_step(self, model, batch: Dict, optimizer) -> torch.Tensor:
        """
        Single training step.
        
        Args:
            model: Model to train
            batch: Training batch
            optimizer: Optimizer
        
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
                    tqdm.write(f"❌ Failed to transfer {key}: {error}")
                    raise RuntimeError(f"Tensor transfer failed: {error}")
                batch_gpu[key] = gpu_tensor
            else:
                batch_gpu[key] = value
        
        transfer_time = time.time() - transfer_start
        if transfer_time > 5.0:
            tqdm.write(f"⚠ Tensor transfer took {transfer_time:.2f}s")
        
        # Forward pass
        # WanModel.forward() expects: x, t, context, seq_len, clip_fea=None, y=None
        # For i2v mode: in_dim=36, so x (16 channels) + y (20 channels) = 36 total
        # batch_gpu contains: latents, prompt_embeds, clip_features, caption
        
        # Get latents: [C, F, H, W] or [C, 1, H, W] for images
        latents = batch_gpu["latents"]  # [C, F, H, W] or [C, 1, H, W], C=16
        
        # For i2v training:
        # - x: noise latents for the video we're generating [16, F, H, W]
        # - y: conditional image latents [20, 1, H, W] (model expects 20 channels)
        # - The model concatenates: torch.cat([x, y], dim=0) -> [36, F, H, W]
        
        # Generate noise latents (x) - random noise for diffusion training
        # x should have shape [16, F, H, W] where F is number of frames
        if latents.dim() == 4:
            # [C, F, H, W] or [C, 1, H, W]
            c, f, h, w = latents.shape
            x_noise = torch.randn(16, f, h, w, device=latents.device, dtype=latents.dtype)
        else:
            raise ValueError(f"Unexpected latents shape: {latents.shape}")
        x = [x_noise]  # Noise latents [16, F, H, W]
        
        # Store noise in batch for loss computation (diffusion models predict noise)
        batch_gpu["noise"] = x_noise
        
        # Conditional image latents (y) - pad from 16 to 20 channels
        # Model expects 20 channels for conditional image
        if latents.shape[0] == 16:
            # Pad with zeros or duplicate channels to get 20 channels
            # Option 1: Pad with zeros
            y_padded = torch.zeros(20, latents.shape[1], latents.shape[2], latents.shape[3], 
                                 device=latents.device, dtype=latents.dtype)
            y_padded[:16] = latents  # Copy original 16 channels
            # Option 2: Duplicate some channels (use first 4 channels again)
            y_padded[16:20] = latents[:4]  # Duplicate first 4 channels
        else:
            raise ValueError(f"Unexpected latents channel count: {latents.shape[0]}, expected 16")
        
        y = [y_padded]  # Conditional image latents [20, 1, H, W]
        
        t = torch.randint(0, 1000, (1,), device=self.accelerator.device, dtype=torch.long)  # Random timestep for training
        context = [batch_gpu["prompt_embeds"]]  # List of [actual_seq_len, hidden_dim] tensors
        clip_fea = batch_gpu.get("clip_features")  # Optional [257, 1280] tensor
        if clip_fea is not None:
            clip_fea = clip_fea.unsqueeze(0)  # Add batch dimension: [1, 257, 1280]
        
        # PEFT wraps the model and tries to intercept forward calls with HuggingFace-style args
        # We need to access the base model or call forward directly
        # Check if model is wrapped by PEFT
        base_model = model
        if hasattr(model, 'base_model'):
            # PEFT wraps the model, access base model
            base_model = model.base_model.model if hasattr(model.base_model, 'model') else model.base_model
        elif hasattr(model, 'get_base_model'):
            # Alternative PEFT API
            base_model = model.get_base_model()
        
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
        
        # Check driver before forward pass
        driver_status = self.driver_monitor.check_driver_status()
        if driver_status.get("is_crashed"):
            tqdm.write(f"🚨 [DRIVER CRASH] Driver crashed before forward pass: {driver_status.get('message')}")
            raise RuntimeError(f"GPU driver crashed: {driver_status.get('message')}")
        
        try:
            forward_start = time.time()
            with self.accelerator.autocast():
                # Call forward directly on base model to bypass PEFT's HuggingFace-style wrapper
                # For i2v mode, provide y (conditional image latents)
                output = base_model.forward(x, t, context, seq_len, clip_fea=clip_fea, y=y)
            
            forward_time = time.time() - forward_start
            if forward_time > 10.0:
                tqdm.write(f"⚠ Forward pass took {forward_time:.2f}s")
            
            # Check driver after forward pass
            crash_info = self.driver_monitor.check_after_operation("forward_pass")
            if crash_info:
                tqdm.write(f"🚨 [DRIVER CRASH] Driver crashed during forward pass: {crash_info.get('message')}")
                raise RuntimeError(f"GPU driver crashed during forward pass: {crash_info.get('message')}")
            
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
                tqdm.write(f"⚠ Loss computation took {check_time:.2f}s")
            
            # Backward pass
            backward_start = time.time()
            # Accelerator handles scaling automatically for mixed precision
            # Loss must be float32 for backward pass
            self.accelerator.backward(loss)
            backward_time = time.time() - backward_start
            if backward_time > 10.0:
                tqdm.write(f"⚠ Backward pass took {backward_time:.2f}s")
            
            # Check driver after backward pass
            crash_info = self.driver_monitor.check_after_operation("backward_pass")
            if crash_info:
                tqdm.write(f"🚨 [DRIVER CRASH] Driver crashed during backward pass: {crash_info.get('message')}")
                # Don't raise here - backward pass might complete even if driver is recovering
                # But log it for tracking
            
            # Optimizer step
            optimizer_start = time.time()
            # Accelerator handles scaler.step() automatically if using mixed precision
            if self.accelerator.sync_gradients:
                optimizer.step()
            optimizer.zero_grad()
            optimizer_time = time.time() - optimizer_start
            if optimizer_time > 5.0:
                tqdm.write(f"⚠ Optimizer step took {optimizer_time:.2f}s")
            
            # Synchronize for ROCm stability
            sync_start = time.time()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sync_time = time.time() - sync_start
            if sync_time > 5.0:
                tqdm.write(f"⚠ GPU sync took {sync_time:.2f}s")
            
            # Check driver after sync (catches crashes during operations)
            crash_info = self.driver_monitor.check_after_operation("sync")
            if crash_info:
                tqdm.write(f"🚨 [DRIVER CRASH] Driver crashed during sync: {crash_info.get('message')}")
                # Don't raise here - sync might fail if driver is recovering
                # But log it for tracking
            
            step_total = time.time() - step_start
            # Only log detailed breakdown if step is slow
            if step_total > 10.0:
                logger.debug(f"Step breakdown: transfer={transfer_time:.2f}s, forward={forward_time:.2f}s, loss={check_time:.2f}s, backward={backward_time:.2f}s, optimizer={optimizer_time:.2f}s, sync={sync_time:.2f}s, total={step_total:.2f}s")
            
            # Memory cleanup after backward pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return loss
        except KeyboardInterrupt:
            # Allow interruption during forward/backward pass
            tqdm.write("⚠ Training step interrupted by user")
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


