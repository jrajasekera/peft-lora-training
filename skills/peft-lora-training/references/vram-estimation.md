# VRAM Estimation

## Why Estimate VRAM?

Running out of VRAM mid-training wastes time and money. Always estimate before starting. Include a 20% safety margin.

## LLM VRAM Estimation

### Base Formula

```
Total VRAM = Model Weights + LoRA Weights + Optimizer States + Gradients + Activations + Safety Margin (20%)
```

### Quick Reference: LLM LoRA Training

| Model Size | LoRA (r=16) | QLoRA (r=16) | Full Fine-Tune |
|-----------|-------------|-------------|----------------|
| 1B | ~8 GB | ~5 GB | ~12 GB |
| 3B | ~14 GB | ~8 GB | ~24 GB |
| 7-8B | ~20 GB | ~10 GB | ~60 GB |
| 13B | ~32 GB | ~16 GB | ~100 GB |
| 70B | ~160 GB | ~40 GB | ~500 GB |

*Batch size 1, bf16, gradient checkpointing enabled*

### Factors That Increase VRAM

| Factor | VRAM Impact |
|--------|-----------|
| Larger batch size | +2-4 GB per batch element |
| Longer sequence length | Scales ~quadratically |
| Higher rank | +0.1-0.5 GB per doubling of rank |
| More target modules | +0.1-0.3 GB per additional module |
| No gradient checkpointing | +30-50% |
| fp32 instead of bf16 | +100% |

## Image Model VRAM Estimation

### Component Breakdown

| Component | SDXL/Pony | Flux |
|-----------|----------|------|
| Base model (bf16) | ~6.5 GB | ~10 GB |
| LoRA weights | 0.1-0.5 GB | 0.1-0.5 GB |
| Optimizer state | 0.3-1.0 GB | 0.3-1.0 GB |
| Gradients | 0.5-2.0 GB | 0.5-2.0 GB |
| Batch latents (per image at 1024x) | 1-2 GB | 1-2 GB |
| Activations cache | 0.5-1.5 GB | 0.5-1.5 GB |
| xformers savings | -1.5 GB | -1.5 GB |

### Formula

```
Total VRAM = (base_model + lora + optimizer + gradients + batch_latents × batch_size + activations - xformers_savings) × 1.2
```

### Quick Reference: Image LoRA Training

#### SDXL / Pony V6 XL

| Rank | Batch 1 | Batch 2 | Batch 4 |
|------|---------|---------|---------|
| 16 | ~10 GB | ~12 GB | ~16 GB |
| 32 | ~11 GB | ~13 GB | ~17 GB |
| 64 | ~12 GB | ~14 GB | ~18 GB |

#### Flux

| Rank | Batch 1 | Batch 2 | Batch 4 |
|------|---------|---------|---------|
| 16 | ~14 GB | ~16 GB | ~20 GB |
| 32 | ~15 GB | ~17 GB | ~21 GB |
| 64 | ~16 GB | ~18 GB | ~22 GB |

*With xformers enabled, bf16 precision, 1024x1024 resolution*

## GPU Recommendations

| GPU | VRAM | Suitable For |
|-----|------|-------------|
| RTX 3060 | 12 GB | QLoRA 7B, Image LoRA (small batch) |
| RTX 3090 / 4090 | 24 GB | LoRA 7-8B, Image LoRA (comfortable), QLoRA 13B |
| A100 40GB | 40 GB | LoRA 13B, QLoRA 70B |
| A100 80GB | 80 GB | LoRA 70B (tight), larger experiments |
| H100 80GB | 80 GB | Same as A100 80GB but faster |
| 2x A100 80GB | 160 GB | Full fine-tune 13B, LoRA 70B (comfortable) |

## VRAM-Saving Techniques (Priority Order)

1. **Use QLoRA** — 4-bit quantization reduces base model memory by ~75%
2. **Enable gradient checkpointing** — trades compute for memory, ~30% savings
3. **Reduce batch size** — use gradient accumulation to compensate
4. **Lower rank** — rank 8 instead of 32 uses ~4x less LoRA memory
5. **Use bf16/fp16** — half the precision, half the memory vs fp32
6. **Enable xformers** — memory-efficient attention, ~1.5 GB savings
7. **Reduce sequence length** — shorter sequences use less memory (LLMs)
8. **Use paged optimizers** — `paged_adamw_8bit` for QLoRA setups
9. **Offload to CPU** — slower but allows training on limited VRAM
10. **Use Flash Attention 2** — efficient attention implementation

## Checking Your VRAM

```bash
# NVIDIA GPU
nvidia-smi

# During training - watch VRAM usage
watch -n 1 nvidia-smi

# In Python
import torch
print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
print(f"Allocated: {torch.cuda.memory_allocated(0) / 1e9:.1f} GB")
print(f"Cached: {torch.cuda.memory_reserved(0) / 1e9:.1f} GB")
```

## Apple Silicon (MPS) Notes

Apple Silicon GPUs (M1/M2/M3/M4) share system memory for GPU compute:

- Training is possible but significantly slower than NVIDIA GPUs
- Not all operations are optimized for MPS
- Some PEFT features (bitsandbytes, xformers) are not available on MPS
- **Recommendation:** Use cloud GPUs for serious training, use MPS for small experiments only
