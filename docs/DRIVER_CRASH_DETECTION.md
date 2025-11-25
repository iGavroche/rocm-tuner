# GPU Driver Crash Detection

## Issue: Driver Crashes Not Being Detected

The original driver monitor implementation was removed, and the current `HealthMonitor` only checks every 100 steps, which can miss transient driver crashes that recover quickly.

## Why Crashes Were Missed

1. **Infrequent Checks**: HealthMonitor only runs every 100 steps
2. **No Operation-Level Checks**: No checks after forward/backward passes where crashes often occur
3. **Recovery Detection**: Crashes that recover quickly (within seconds) were missed
4. **No Crash History**: No tracking of crash patterns

## New Driver Monitor Implementation

### Features

1. **Frequent Checks**: Checks every 0.5 seconds (configurable)
2. **Operation-Level Detection**: Checks after forward pass, backward pass, and sync operations
3. **Crash History**: Tracks all crashes with timestamps and types
4. **Recovery Detection**: Detects when driver recovers from crashes
5. **Crash Statistics**: Provides summary of total crashes, recoveries, and crash rate

### Detection Methods

1. **CUDA Availability Check**: `torch.cuda.is_available()`
2. **Responsiveness Test**: Simple tensor operation to test driver
3. **Exception Handling**: Catches RuntimeError during operations
4. **Post-Operation Checks**: Checks after critical GPU operations

### Integration Points

The driver monitor is now integrated at:

1. **Before Forward Pass**: Checks driver before starting forward pass
2. **After Forward Pass**: Checks if driver crashed during forward pass
3. **After Sync**: Checks after `torch.cuda.synchronize()`
4. **Periodic Checks**: Every 10 steps during training
5. **Training Summary**: Logs crash statistics at end of training

## Usage

The driver monitor is automatically initialized and used during training. No configuration needed.

### Manual Check

```python
from trainer.diagnostics.driver_monitor import get_driver_monitor

monitor = get_driver_monitor()
status = monitor.check_driver_status()
if status.get("is_crashed"):
    print(f"Driver crashed: {status['message']}")
```

### Get Statistics

```python
stats = monitor.get_stats()
print(f"Total crashes: {stats['total_crashes']}")
print(f"Total recoveries: {stats['total_recoveries']}")
```

## Log Output

During training, you'll see:

```
[DRIVER CRASH #1] CUDA/ROCm not available at 1234.56
[DRIVER RECOVERY #1] Driver recovered after 2.34s. Total crashes: 1
```

At the end of training:

```
============================================================
GPU Driver Monitoring Summary
============================================================
Total crashes detected: 3
Total recoveries: 3
Currently crashed: False
Recent crashes:
  - CUDA/ROCm became unavailable at 1234.56
  - Driver crashed during forward_pass: RuntimeError(...) at 1235.12
  - Driver recovered after 2.34s at 1236.90
============================================================
```

## Crash Types Detected

1. **Unavailable**: CUDA/ROCm becomes unavailable
2. **Runtime Error**: CUDA operations fail with RuntimeError
3. **Operation Crash**: Driver crashes during specific operations (forward, backward, sync)

## Impact on Training

- **Crashes Detected**: Training will log the crash and may raise an exception
- **Recoveries Detected**: Training continues after recovery is detected
- **Statistics**: Summary at end helps identify problematic patterns

## Troubleshooting

If you see many crashes:

1. **Check GPU Temperature**: Overheating can cause crashes
2. **Check Power Supply**: Insufficient power can cause crashes
3. **Check Driver Version**: Update GPU drivers
4. **Check Memory**: Reduce batch size or model size
5. **Check ROCm Version**: Some ROCm versions are more stable

## Configuration

You can adjust the check interval:

```python
monitor = get_driver_monitor(check_interval=1.0)  # Check every 1 second
```

Lower intervals = more frequent checks but more overhead.





