# PEFT Methods Comparison

## Overview

Parameter-Efficient Fine-Tuning (PEFT) encompasses several methods for adapting large models with minimal parameter updates. LoRA is the most popular, but other methods have their niches.

## Method Details

### LoRA (Low-Rank Adaptation)

The standard and most widely used approach. Adds low-rank decomposition matrices to attention layers.

```python
from peft import LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

**Pros:** Well-tested, broad support, good quality, mergeable into base model
**Cons:** Fixed rank across all layers, manual module selection

### QLoRA (Quantized LoRA)

LoRA applied to a 4-bit quantized base model. Dramatically reduces memory with minimal quality loss.

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
```

**Pros:** 75-85% memory savings, makes large model training accessible
**Cons:** Slightly slower training, requires bitsandbytes, merge can be lossy

### AdaLoRA (Adaptive LoRA)

Automatically adjusts rank per layer based on importance scores. Layers that need more capacity get higher rank.

```python
from peft import AdaLoraConfig

config = AdaLoraConfig(
    init_r=64,          # Starting rank
    target_r=16,        # Target average rank
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
```

**Pros:** Optimal rank allocation, can outperform fixed-rank LoRA
**Cons:** Slower training, more complex, less tooling support

### DoRA (Weight-Decomposed Low-Rank Adaptation)

Decomposes weights into magnitude and direction, applying LoRA only to the direction component. Often achieves better convergence.

```python
from peft import LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,
    use_dora=True,    # Enable DoRA
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

**Pros:** Better convergence, closer to full fine-tuning quality
**Cons:** Slightly more memory, newer (less battle-tested)

### IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations)

Learns rescaling vectors instead of matrices. Extremely parameter-efficient.

```python
from peft import IA3Config

config = IA3Config(
    target_modules=["k_proj", "v_proj", "down_proj"],
    feedforward_modules=["down_proj"],
    task_type="CAUSAL_LM",
)
```

**Pros:** Fewest parameters (~0.01%), fastest training, lowest memory
**Cons:** Lower quality ceiling, less expressive than LoRA

### Prefix Tuning

Prepends learnable virtual tokens to the input. The model learns to condition on these tokens.

```python
from peft import PrefixTuningConfig

config = PrefixTuningConfig(
    num_virtual_tokens=20,
    task_type="CAUSAL_LM",
)
```

**Pros:** Very parameter-efficient, no weight modification
**Cons:** Reduces effective context length, moderate quality

### Prompt Tuning

Similar to prefix tuning but simpler — learns soft prompt embeddings prepended to the input.

```python
from peft import PromptTuningConfig, PromptTuningInit

config = PromptTuningConfig(
    num_virtual_tokens=20,
    prompt_tuning_init=PromptTuningInit.TEXT,
    prompt_tuning_init_text="Classify the sentiment of this text: ",
    task_type="CAUSAL_LM",
)
```

**Pros:** Simplest PEFT method, tiny adapter size
**Cons:** Limited expressiveness, best for simple task adaptation

## Comparison Table

| Method | Trainable Params | Memory Savings | Quality | Training Speed | Mergeable | Best For |
|--------|-----------------|---------------|---------|---------------|-----------|----------|
| LoRA | 0.1-1% | 60-70% | High | Fast | Yes | General fine-tuning |
| QLoRA | 0.1-1% | 75-85% | High | Moderate | Yes* | Limited VRAM |
| AdaLoRA | 0.1-1% | 60-70% | Higher | Slower | Yes | Optimal adaptation |
| DoRA | 0.1-1% | 55-65% | Higher | Moderate | Yes | Best quality |
| IA3 | ~0.01% | 80-90% | Moderate | Fastest | Yes | Quick adaptation |
| Prefix Tuning | ~0.1% | 85-95% | Moderate | Fast | No | Generation tasks |
| Prompt Tuning | ~0.01% | 90-95% | Lower | Fastest | No | Simple tasks |

*QLoRA merge may introduce quantization artifacts

## Decision Flow

```
Need maximum quality with available VRAM?
  → DoRA or AdaLoRA

Need to train a 70B+ model on consumer GPU?
  → QLoRA

Need fast iteration and good quality?
  → LoRA (standard choice)

Need absolute minimum resources?
  → IA3 or Prompt Tuning

Training an image model?
  → LoRA (only well-supported method for image models)
```

## Integration with Training Frameworks

### TRL (Transformer Reinforcement Learning)

```python
from trl import SFTTrainer, SFTConfig

training_args = SFTConfig(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    bf16=True,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,
)
trainer.train()
```

### Axolotl (YAML-based)

```yaml
base_model: meta-llama/Llama-3.1-8B
adapter: lora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
sequence_len: 4096
micro_batch_size: 4
gradient_accumulation_steps: 4
num_epochs: 3
learning_rate: 2e-4
bf16: true
```

## Loading and Using Adapters

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B")

# Load adapter
model = PeftModel.from_pretrained(base_model, "path/to/adapter")

# For permanent merge (no adapter overhead at inference)
merged_model = model.merge_and_unload()
merged_model.save_pretrained("path/to/merged")
```

## Performance Benchmarks (Approximate)

### Memory Usage (Llama 3.1 8B, Rank 16)

| Method | Peak VRAM | vs Full FT |
|--------|----------|-----------|
| Full Fine-Tune | ~60 GB | baseline |
| LoRA | ~20 GB | -67% |
| QLoRA (4-bit) | ~10 GB | -83% |
| IA3 | ~18 GB | -70% |

### Quality (MMLU Benchmark, Approximate)

| Method | 5-shot MMLU | vs Base |
|--------|------------|---------|
| Base Llama 3.1 8B | 65.0 | baseline |
| Full Fine-Tune | 68.5 | +3.5 |
| LoRA r=16 | 67.8 | +2.8 |
| QLoRA r=16 | 67.2 | +2.2 |
| IA3 | 66.5 | +1.5 |
