# LoRA Fundamentals

## What is a Base Model?

A base model is a large neural network that has been pre-trained on massive amounts of data. For LLMs, this means billions of text tokens. For image models, this means billions of image-text pairs. The base model has learned general capabilities — language understanding, image generation — but hasn't been specialized for your specific use case.

Examples:
- **LLMs:** Llama 3.1, Mistral, Gemma, GPT-2
- **Image models:** Stable Diffusion XL (SDXL), Pony V6 XL, Flux

## What is LoRA?

**LoRA** (Low-Rank Adaptation) is a technique for efficiently fine-tuning a pre-trained model. Instead of modifying all the model's parameters (which requires enormous compute and memory), LoRA adds small, trainable "adapter" matrices alongside the frozen original weights.

### The Key Insight

A full model might have 8 billion parameters. LoRA training typically modifies only 0.1-1% of them — around 10-80 million parameters. This means:

- **Much less VRAM** — you can train on consumer GPUs
- **Much faster** — minutes to hours instead of days
- **Small file sizes** — LoRA files are typically 10-200 MB vs 5-15 GB for a full model
- **Composable** — you can stack multiple LoRAs on the same base model

### How It Works (Simplified)

1. You show the model your training data (images + descriptions, or text examples)
2. The model compares its output to your data and adjusts the LoRA adapter weights
3. After training, only the small adapter weights are saved
4. At inference time, the adapter weights are combined with the base model

### The Rank Parameter

LoRA works by decomposing weight updates into two smaller matrices. The **rank** (`r`) controls the size of these matrices:

- **Low rank (4-8):** Fewer parameters, faster training, lower capacity. Good for simple adaptations.
- **Medium rank (16-32):** Good balance for most use cases.
- **High rank (64-128):** More capacity, slower training, higher VRAM. For complex adaptations.

Think of rank like resolution: higher rank can capture finer details, but costs more.

### The Alpha Parameter

Alpha (`lora_alpha`) is a scaling factor that controls how strongly the LoRA adaptation is applied during training. Common choices:

- **Alpha = rank:** Standard scaling (effective scaling = 1.0)
- **Alpha = 2 * rank:** More aggressive adaptation
- **Alpha = rank / 2:** More conservative adaptation

The effective scaling factor is `alpha / rank`. Higher means stronger influence from the LoRA weights.

## Types of Fine-Tuning

### For LLMs

| Type | Goal | Example |
|------|------|---------|
| Instruction tuning | Follow instructions better | Train on instruction-response pairs |
| Domain adaptation | Specialize in a domain | Train on medical/legal/code text |
| Chat fine-tuning | Conversational ability | Train on multi-turn dialogues |
| Task-specific | Excel at one task | Train on classification/summarization data |

### For Image Models

| Type | Goal | Example | Recommended Images |
|------|------|---------|-------------------|
| Character | Generate a specific character | Consistent identity across poses | 15-40 |
| Style | Replicate an artistic style | Diverse subjects, consistent technique | 20-100 (sweet spot: 30-50) |
| Object/Concept | Generate a specific object | Varied angles, backgrounds, scales | 10-30 |

## Trigger Words

For image LoRAs, a **trigger word** is a unique token that activates the LoRA's learned concept. Rules:

1. **Must be unique** — don't use common words. Use something like `ohwx_style` or `sks_person`
2. **Must appear in every caption** — consistency is critical
3. **Place at the start of captions** — `ohwx_style, a landscape painting of mountains...`
4. **Use during inference** — include the trigger word in your generation prompt

## Overfitting vs Underfitting

| Symptom | Problem | Cause | Fix |
|---------|---------|-------|-----|
| Output copies training data exactly | Overfitting | Too many epochs, too high LR, too small dataset | Reduce epochs, lower LR, add more data |
| Trigger word has no effect | Underfitting | Too few epochs, too low LR | More epochs, higher LR |
| Works at weight 1.0 only | Mild overfitting | Slightly too many epochs | Use earlier checkpoint |
| Artifacts / distortion | Severe overfitting | Way too many epochs or bad data | Reduce epochs significantly, audit dataset |
| Partial effect | Good starting point | Needs more training | Continue training or add data |

## LoRA vs Full Fine-Tuning

| Aspect | LoRA | Full Fine-Tuning |
|--------|------|-----------------|
| VRAM | 8-24 GB | 40-80+ GB |
| Training time | Minutes to hours | Hours to days |
| Output size | 10-200 MB | 5-15 GB |
| Quality ceiling | ~95% of full | 100% (by definition) |
| Composability | Stack multiple LoRAs | One model per fine-tune |
| Risk of catastrophic forgetting | Low | Higher |
| Recommended for most users | Yes | Only with significant resources |
