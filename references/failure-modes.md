# Failure Modes: Diagnosis and Fixes

## Quick Diagnosis Table

| Symptom | Likely Cause | Priority Fix |
|---------|-------------|-------------|
| Blurry/soft output | Overtrained | Use earlier checkpoint, reduce epochs |
| Trigger word ignored | Undertrained or missing from captions | Check captions, add more epochs |
| Copies training images exactly | Severely overfitted | Reduce epochs significantly, add data |
| Wrong colors/palette | Captions missing color descriptions | Add color/palette to captions |
| Only works at weight 1.0 | Too few training steps | More epochs or higher LR |
| Artifacts/distortion | Dataset quality issues or overfitting | Audit dataset, reduce epochs |
| Partial effect | Insufficient diversity or too few epochs | Check dataset diversity, continue training |
| NaN loss | Learning rate too high | Lower LR by 10x |
| Loss not decreasing | LR too low or adapter not applied | Raise LR, verify adapter targets |
| Slow training | Missing optimizations | Enable xformers, bf16, Flash Attention |

---

## Detailed Failure Analysis

### Blurry / Soft Output

**What's happening:** The model has been trained too long and is losing the ability to generate sharp details. It's averaging out fine details across training examples.

**Cause:** Too many epochs relative to dataset size.

**How to check:**
- Compare output at different checkpoints — earlier ones should be sharper
- Test at lower LoRA weights — if 0.3 looks sharp but 0.7 doesn't, it's overtrained

**Fixes (priority order):**
1. Use an earlier checkpoint (try the one at 50-60% of total steps)
2. Reduce epochs by 30-50%
3. Lower learning rate by 50%
4. Add more training images to slow down overfitting

### Trigger Word Ignored

**What's happening:** The model hasn't learned to associate the trigger word with the training concept, so including it in a prompt has no effect.

**Cause:** Trigger word missing from captions, too few epochs, or learning rate too low.

**How to check:**
- Verify trigger word is in every caption file
- Generate with and without trigger word — if no difference, it's not learned
- Check training loss — if it barely decreased, training didn't happen

**Fixes (priority order):**
1. Verify trigger word is present in ALL captions (most common fix)
2. Increase epochs by 50-100%
3. Increase learning rate by 2-3x
4. Verify LoRA adapter is actually being applied (check trainable parameters)

### Copies Training Images Exactly

**What's happening:** The model has memorized the training data instead of learning the concept. It reproduces training images regardless of the prompt.

**Cause:** Severe overfitting — too many epochs, too small dataset, or too high rank.

**How to check:**
- Generate with very different prompts — if results look similar to training data, it's memorization
- Test at low weights (0.2-0.3) — memorized LoRAs still reproduce training data

**Fixes (priority order):**
1. Reduce epochs to 30-50% of current value
2. Add more diverse training images
3. Reduce rank (try rank 8 or 16)
4. Lower learning rate

### Wrong Colors/Palette

**What's happening:** The model has learned shapes and composition but not the correct colors, or it's applying colors from a different training image.

**Cause:** Captions don't describe color information, so the model doesn't learn color associations.

**How to check:**
- Read your captions — do they mention specific colors and palettes?
- Compare training images' colors to generated output

**Fixes (priority order):**
1. Add explicit color/palette descriptions to every caption
2. Recaption with style layer including color information
3. If using tags, add color-specific tags

### Only Works at Weight 1.0

**What's happening:** The LoRA's effect is too subtle at normal weights, only becoming visible at maximum strength.

**Cause:** Not enough training steps — the model hasn't learned the concept strongly enough.

**How to check:**
- Test at weights 0.3, 0.5, 0.7, 1.0 — effect should be visible by 0.5-0.7

**Fixes (priority order):**
1. Increase epochs by 50-100%
2. Increase learning rate slightly
3. Increase rank (more capacity to learn)

### NaN Loss

**What's happening:** Training has diverged — the loss value has become "Not a Number," meaning the model's weights have become nonsensical.

**Cause:** Learning rate too high, causing explosive gradient updates.

**How to check:**
- Training logs will show `nan` or `inf` in loss values
- Usually happens within the first 10-20% of training

**Fixes (priority order):**
1. Lower learning rate by 10x
2. Enable gradient clipping (max_grad_norm = 1.0)
3. Reduce batch size
4. Check for corrupted images in dataset

### Loss Not Decreasing

**What's happening:** The training loss stays flat — the model isn't learning.

**Cause:** Learning rate too low, adapter not properly applied, or data issue.

**How to check:**
- Plot or read loss values — should decrease over time
- Check if trainable parameters > 0

**Fixes (priority order):**
1. Increase learning rate by 3-5x
2. Verify LoRA adapter is targeting correct modules (`model.print_trainable_parameters()`)
3. Check dataset is being loaded correctly
4. Verify captions exist and are being read

### Artifacts / Distortion

**What's happening:** Output has unnatural visual glitches — color banding, face deformation, floating limbs, random noise patches.

**Cause:** Usually bad training data (low quality images, JPEG artifacts) or overfitting.

**How to check:**
- Do artifacts appear at all weights, or only at high weights?
- All weights → data quality issue
- Only high weights → mild overfitting

**Fixes (priority order):**
1. Audit dataset for quality issues (JPEG compression, watermarks, low resolution)
2. Remove problematic images
3. If overfitting: reduce epochs, use earlier checkpoint
4. Enable noise offset (0.05) if not already

## LLM-Specific Failures

### Repetitive/Looping Output

**Cause:** Overtrained, or repetition penalty not set during inference.

**Fixes:**
1. Use earlier checkpoint
2. Set `repetition_penalty=1.1` during inference
3. Lower `temperature` to 0.7-0.8

### Catastrophic Forgetting

**What's happening:** Model excels at fine-tuned task but has lost general abilities.

**Cause:** Too many epochs, too high learning rate, or too few target modules (overfitting to limited parameters).

**Fixes:**
1. Reduce epochs (1-3 is often enough for LLMs)
2. Lower learning rate
3. Use a validation set to detect forgetting during training

### Wrong Format Output

**What's happening:** Model ignores chat template or produces wrong format.

**Cause:** Training data format doesn't match the model's expected format.

**Fixes:**
1. Verify training data uses the correct chat template for the base model
2. Check tokenizer's `chat_template` is being applied correctly
