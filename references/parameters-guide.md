# Training Parameters Guide

Every training parameter explained in plain language.

## Critical Parameters

### Learning Rate

How aggressively the model adjusts its weights on each training step.

| Optimizer | Recommended LR | Notes |
|-----------|----------------|-------|
| Prodigy | 1.0 | Adaptive — it finds the real LR automatically |
| AdamW | 1e-4 to 5e-4 (LLM), 1e-4 (image) | Most common default |
| Lion | 1e-5 to 3e-5 | Much lower than AdamW |

**Too high:** Loss explodes or oscillates → NaN values, garbage output
**Too low:** Training is extremely slow or model barely changes

### Epochs

How many times the model sees the entire dataset.

| Training Type | Quick | Standard | Thorough |
|--------------|-------|----------|----------|
| Image: Character | 3-5 | 10-15 | 20-25 |
| Image: Style | 5-8 | 12-18 | 20-30 |
| Image: Object | 3-5 | 8-12 | 15-20 |
| LLM: Instruction | 1-2 | 3-5 | 5-10 |
| LLM: Domain | 2-3 | 3-5 | 5-8 |

**Too many:** Overfitting — model memorizes training data
**Too few:** Underfitting — model barely learns the concept

### Batch Size

How many samples the model processes before updating weights.

| Batch Size | VRAM Impact | Training Effect |
|-----------|-------------|-----------------|
| 1 | Lowest | Noisy gradients, slower convergence |
| 2-4 | Moderate | Good balance for most setups |
| 8+ | High | Smoother gradients, faster convergence |

**Rule of thumb:** Use the largest batch size that fits in VRAM. If it doesn't fit, use gradient accumulation.

### Network Rank (dim)

The rank of the LoRA adapter matrices. Controls capacity.

| Rank | Parameters | File Size | Capacity | Best For |
|------|-----------|-----------|----------|----------|
| 4 | ~2M | ~8 MB | Low | Simple, focused adaptations |
| 8 | ~5M | ~20 MB | Low-Medium | Character LoRAs (simple) |
| 16 | ~10M | ~40 MB | Medium | Most use cases |
| 32 | ~20M | ~80 MB | Medium-High | Style LoRAs, complex concepts |
| 64 | ~40M | ~160 MB | High | Maximum detail, complex styles |
| 128 | ~80M | ~320 MB | Very High | Rarely needed, diminishing returns |

### Network Alpha

Scaling factor for the LoRA weights. Controls effective learning rate of the LoRA.

| Alpha Setting | Effective Scale | Effect |
|--------------|----------------|--------|
| alpha = rank | 1.0 | Standard — most common |
| alpha = rank / 2 | 0.5 | Conservative — gentler training |
| alpha = rank * 2 | 2.0 | Aggressive — stronger adaptation |

**Common practice:** Set alpha equal to rank, or half of rank. Either works.

## Advanced Parameters

### Warmup Steps / Warmup Ratio

Gradually increases learning rate from 0 to the target over N steps. Prevents early instability.

- **LLMs:** 5-10% of total steps is standard
- **Image LoRAs:** 5-10% or 50-100 steps
- **With Prodigy:** Usually not needed (adaptive)

### Gradient Accumulation Steps

Simulates a larger batch size without extra VRAM. If batch size is 1 and gradient accumulation is 4, effective batch size is 4.

```
Effective batch size = batch_size × gradient_accumulation_steps
```

Use when you can't fit a larger batch in VRAM but want smoother training.

### Mixed Precision

Training with lower precision numbers to save VRAM and increase speed.

| Mode | VRAM Savings | Quality | Compatibility |
|------|-------------|---------|---------------|
| fp32 | None | Best | Universal |
| bf16 | ~40% | Near-best | Ampere+ GPUs (3000+, A100) |
| fp16 | ~40% | Good | Most modern GPUs |

**Recommendation:** Use `bf16` if your GPU supports it, `fp16` otherwise. Only use `fp32` for debugging.

### Clip Skip

For image models only. Controls which CLIP encoder layer is used.

| Model | Recommended clip_skip |
|-------|---------------------|
| SDXL | 1 (default) |
| Pony V6 XL | 2 |
| SD 1.5 | 1 or 2 |

**Must match generation settings.** If you train with clip_skip=2, generate with clip_skip=2.

### Noise Offset

For image models. Adds noise to training, which can improve dynamic range (better blacks and whites).

- **Range:** 0.0 to 0.1
- **Recommended:** 0.05 for most cases
- **0.0:** Standard training
- **0.1:** Maximum effect — can sometimes cause color shifts

### Weight Decay

Regularization technique that slightly penalizes large weights, helping prevent overfitting.

- **AdamW default:** 0.01
- **Range:** 0.0 to 0.1
- **With Prodigy:** Usually leave at 0.0

### Max Gradient Norm (Gradient Clipping)

Prevents exploding gradients by capping the gradient magnitude.

- **Default:** 1.0
- **Range:** 0.5 to 2.0
- **If you see NaN loss:** Try lowering to 0.5

## Parameter Interactions

Parameters don't exist in isolation. Key interactions:

| If You Change... | Also Consider... |
|-----------------|-----------------|
| Increase rank | May need to lower LR slightly |
| Increase batch size | Can often increase LR proportionally |
| More epochs | Watch for overfitting, consider lowering LR |
| Use gradient accumulation | Effective batch size changes — adjust LR accordingly |
| Switch optimizers | LR must change (Prodigy vs AdamW have very different LR ranges) |

## Recommended Starting Points

### LLM LoRA (First Run)
```
rank: 16
alpha: 32
lr: 2e-4 (AdamW) or 1.0 (Prodigy)
epochs: 3
batch_size: 4
gradient_accumulation: 4
warmup_ratio: 0.05
mixed_precision: bf16
```

### Image LoRA (First Run)
```
rank: 32
alpha: 16
lr: 1.0 (Prodigy) or 1e-4 (AdamW)
epochs: 15
batch_size: 1-2
warmup_steps: 50-100
mixed_precision: bf16
noise_offset: 0.05
```
