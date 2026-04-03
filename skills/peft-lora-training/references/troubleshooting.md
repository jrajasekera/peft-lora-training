# Troubleshooting

## Installation Issues

### bitsandbytes CUDA Error

**Error:** `RuntimeError: CUDA Setup failed despite GPU being available`

**Fix:**
```bash
# Reinstall with CUDA support
pip uninstall bitsandbytes
pip install bitsandbytes

# If that doesn't work, specify CUDA version
CUDA_VERSION=118 pip install bitsandbytes  # For CUDA 11.8
CUDA_VERSION=121 pip install bitsandbytes  # For CUDA 12.1
```

### Triton Import Error

**Error:** `ModuleNotFoundError: No module named 'triton'`

**Fix:**
```bash
pip install triton  # Linux only — Triton is not available on Windows
```

### Version Conflicts

**Error:** Various `ImportError` or `AttributeError` messages

**Fix:** Ensure compatible versions:
```bash
pip install peft>=0.13.0 transformers>=4.45.0 torch>=2.0.0 bitsandbytes>=0.43.0 accelerate>=0.34.0
```

---

## Training Issues

### CUDA Out of Memory (OOM)

**Error:** `torch.cuda.OutOfMemoryError: CUDA out of memory`

**Fixes (try in order):**
1. Reduce batch size to 1
2. Enable gradient checkpointing: `model.gradient_checkpointing_enable()`
3. Use QLoRA instead of LoRA
4. Lower rank (r=8 instead of r=16)
5. Reduce sequence length / image resolution

### Loss Not Decreasing

**What to check:**
```python
# Verify adapter is training
model.print_trainable_parameters()
# Should show > 0 trainable parameters

# Check learning rate is reasonable
# AdamW: 1e-4 to 5e-4
# Prodigy: 1.0
# Lion: 1e-5 to 3e-5
```

### NaN Loss

**What to check:**
1. Learning rate too high → reduce by 10x
2. Data quality issue → check for corrupted files
3. Numerical precision → try fp32 for debugging
4. Gradient clipping → set `max_grad_norm=1.0`

### Adapter Not Training

**Symptoms:** Loss doesn't move, output identical to base model

**Fix:**
```python
# Check target modules exist
for name, _ in model.named_modules():
    print(name)
# Verify your target_modules match actual module names

# Check parameters are trainable
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"Trainable: {name}")
```

---

## Loading Issues

### Adapter Loading Failure

**Error:** `ValueError: Can't find adapter weights`

**Fix:**
```python
# Check the adapter directory contains adapter_model.safetensors or adapter_model.bin
import os
print(os.listdir("path/to/adapter"))
# Should contain: adapter_config.json, adapter_model.safetensors (or .bin)
```

### Base Model Mismatch

**Error:** `RuntimeError: size mismatch for ...`

**Cause:** Adapter was trained on a different model architecture.

**Fix:** Load the exact same base model used during training. The model name is stored in `adapter_config.json`.

### safetensors vs PyTorch Format

```python
# Load safetensors format (preferred)
model = PeftModel.from_pretrained(base_model, "adapter_path")

# If only .bin available, should still work automatically
# If not, convert:
from safetensors.torch import save_file
import torch
state_dict = torch.load("adapter_model.bin")
save_file(state_dict, "adapter_model.safetensors")
```

---

## Inference Issues

### Slow Generation

**Fixes:**
1. Merge adapter into base model: `model.merge_and_unload()`
2. Use Flash Attention 2: `attn_implementation="flash_attention_2"`
3. Use `torch.compile(model)` for PyTorch 2+
4. Use vLLM or TGI for production inference

### Output Quality Issues

**Too repetitive:**
```python
# Increase repetition penalty
outputs = model.generate(
    **inputs,
    repetition_penalty=1.15,
    temperature=0.7,
    top_p=0.9,
)
```

**Too random/incoherent:**
```python
# Lower temperature, tighten sampling
outputs = model.generate(
    **inputs,
    temperature=0.5,
    top_p=0.85,
    top_k=50,
)
```

### Wrong Adapter Active

```python
# Check which adapter is active
print(model.active_adapter)

# Set the correct one
model.set_adapter("my_adapter")

# Verify
print(model.active_adapter)
```

---

## QLoRA-Specific Issues

### Quantization Errors

**Error:** `ValueError: ... is not a valid quantization type`

**Fix:** Use `nf4` or `fp4`:
```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",  # or "fp4"
)
```

### QLoRA OOM

Even with 4-bit, large models can OOM. Additional fixes:
```python
# Use paged optimizer
training_args = TrainingArguments(
    optim="paged_adamw_8bit",
    # ...
)

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Use smaller sequence length
training_args = TrainingArguments(
    max_seq_length=2048,  # Instead of 4096
    # ...
)
```

### Merge Failures

**Error during `merge_and_unload()`:**

QLoRA merge requires dequantizing the base model, which needs significant CPU RAM.

```python
# Ensure enough system RAM (2x model size in fp16)
# Load in fp16 for merge
model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16,
    device_map="cpu",  # Load to CPU for merge
)
model = PeftModel.from_pretrained(model, adapter_path)
merged = model.merge_and_unload()
```

---

## Image Training Backend Issues

### Kohya: Missing xformers

```bash
pip install xformers
# Must match your PyTorch + CUDA version
# Check: python -c "import xformers; print(xformers.__version__)"
```

### Kohya: Black Images

**Cause:** Usually a clip_skip mismatch or broken TOML config.

**Fix:** Verify `clip_skip` matches the base model (1 for SDXL, 2 for Pony). Check TOML syntax.

### SimpleTuner: Multi-Aspect-Ratio Issues

**Cause:** Images with extreme aspect ratios can cause problems.

**Fix:** Crop or pad images to reasonable aspect ratios (between 1:2 and 2:1).

---

## CUDA / PyTorch Compatibility

### Checking Versions

```bash
# CUDA version
nvidia-smi  # Shows driver CUDA version
nvcc --version  # Shows toolkit CUDA version

# PyTorch CUDA version
python -c "import torch; print(torch.version.cuda)"

# PyTorch version
python -c "import torch; print(torch.__version__)"
```

### Compatible Combinations

| CUDA | PyTorch | Install Command |
|------|---------|----------------|
| 11.8 | 2.0-2.4 | `pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| 12.1 | 2.1-2.5 | `pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| 12.4 | 2.4+ | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |

### Mismatch Symptoms

| Symptom | Likely Cause |
|---------|-------------|
| `CUDA error: no kernel image` | PyTorch compiled for wrong CUDA version |
| `undefined symbol` errors | Driver too old for CUDA version |
| Training works but is very slow | CPU fallback due to CUDA mismatch |

---

## Performance Profiling

### Memory Profiling

```python
import torch

def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"Allocated: {allocated:.2f} GB")
        print(f"Reserved:  {reserved:.2f} GB")
        print(f"Total:     {total:.2f} GB")
        print(f"Free:      {total - reserved:.2f} GB")

print_gpu_memory()
```

### Speed Benchmarking

```python
import time
import torch

torch.cuda.synchronize()
start = time.time()

# Run N training steps
for i in range(10):
    trainer.training_step(model, batch)

torch.cuda.synchronize()
elapsed = time.time() - start
print(f"10 steps in {elapsed:.1f}s ({elapsed/10:.2f}s/step)")
```

---

## Getting Help

When reporting issues, include:

1. **Environment:** Python version, PyTorch version, CUDA version, peft version, GPU model
2. **Config:** Full LoRA config, training arguments
3. **Error:** Complete traceback
4. **Steps to reproduce:** Minimal code that triggers the issue
5. **What you tried:** Solutions already attempted

### Useful Debug Template

```
Environment:
- Python: X.Y.Z
- PyTorch: X.Y.Z+cuXXX
- PEFT: X.Y.Z
- Transformers: X.Y.Z
- GPU: NVIDIA XXXX (XX GB)
- CUDA: XX.X

Config:
- Base model: ...
- LoRA rank: X
- Target modules: [...]
- Learning rate: X
- Epochs: X

Error:
<paste full traceback>

Steps to reproduce:
<minimal code>
```
