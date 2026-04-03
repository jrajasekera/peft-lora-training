# Advanced Techniques

## DoRA (Weight-Decomposed Low-Rank Adaptation)

DoRA decomposes pre-trained weights into magnitude and direction, applying LoRA only to the direction component. This often achieves better convergence and quality than standard LoRA.

```python
from peft import LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,
    use_dora=True,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

**When to use:** When you want the best quality LoRA and can afford slightly more memory.

## AdaLoRA (Adaptive Rank)

Automatically adjusts rank per layer. Layers that contribute more get higher rank; less important layers get pruned.

```python
from peft import AdaLoraConfig

config = AdaLoraConfig(
    init_r=64,
    target_r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)
```

**When to use:** When you want optimal parameter allocation without manually tuning per-layer rank.

## LoRA+ (Asymmetric Learning Rates)

Uses different learning rates for the A and B matrices in LoRA. The B matrix (closer to output) typically benefits from a higher learning rate.

```python
from peft import LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

# Use with optimizer groups:
# Set B matrix LR to 2-8x the A matrix LR
```

**When to use:** Advanced optimization for squeezing out extra quality.

## rsLoRA (Rank-Stabilized LoRA)

Adjusts the scaling factor to be proportional to `1/sqrt(r)` instead of `1/r`, which stabilizes training at higher ranks.

```python
from peft import LoraConfig

config = LoraConfig(
    r=64,
    lora_alpha=64,
    use_rslora=True,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

**When to use:** When training with high rank (64+) and experiencing instability.

## LoftQ (LoRA-Fine-Tuning-aware Quantization)

Initializes LoRA weights to compensate for quantization error, providing a better starting point than random initialization.

```python
from peft import LoraConfig, LoftQConfig

loftq_config = LoftQConfig(loftq_bits=4, loftq_iter=4)

config = LoraConfig(
    r=16,
    lora_alpha=32,
    init_lora_weights="loftq",
    loftq_config=loftq_config,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

**When to use:** QLoRA training where you want to minimize quantization quality loss.

## Custom Module Targeting

### Targeting Specific Layers

```python
# Only target layers 0-15 (first half of a 32-layer model)
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    layers_to_transform=list(range(16)),
    task_type="CAUSAL_LM",
)
```

### Targeting by Pattern

```python
# Target all linear layers matching a pattern
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[".*proj.*"],  # Regex pattern
    task_type="CAUSAL_LM",
)
```

### Excluding Specific Modules

```python
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    modules_to_save=["lm_head"],  # Train these fully (not LoRA)
    task_type="CAUSAL_LM",
)
```

## Embedding and LM Head Training

For vocabulary extension or domain-specific token learning:

```python
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    modules_to_save=["embed_tokens", "lm_head"],  # Full training for these
    task_type="CAUSAL_LM",
)

# If adding new tokens:
tokenizer.add_tokens(["<domain_token>"])
model.resize_token_embeddings(len(tokenizer))
```

## Multi-Adapter Patterns

### Loading Multiple Adapters

```python
from peft import PeftModel

# Load first adapter
model = PeftModel.from_pretrained(base_model, "adapter_1", adapter_name="style")

# Load second adapter
model.load_adapter("adapter_2", adapter_name="domain")

# Switch between adapters
model.set_adapter("style")   # Use style adapter
model.set_adapter("domain")  # Use domain adapter
```

### Adapter Merging

```python
# Merge two adapters with weights
model.add_weighted_adapter(
    adapters=["style", "domain"],
    weights=[0.7, 0.3],
    adapter_name="combined",
)
model.set_adapter("combined")
```

### Dynamic Adapter Selection

```python
# Disable all adapters (use base model)
with model.disable_adapter():
    base_output = model.generate(**inputs)

# Generate with specific adapter
model.set_adapter("style")
adapted_output = model.generate(**inputs)
```

## Memory Optimization Techniques

### Gradient Checkpointing

Trades compute for memory — recomputes activations during backward pass instead of storing them.

```python
model.gradient_checkpointing_enable()
# or in TrainingArguments:
# gradient_checkpointing=True
```

Saves ~30% VRAM at the cost of ~20% slower training.

### CPU Offloading

Moves optimizer states and some model weights to CPU RAM:

```python
from accelerate import Accelerator

accelerator = Accelerator(cpu=True)
# or use DeepSpeed ZeRO Stage 3 offloading
```

### Flash Attention 2

More efficient attention computation:

```python
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
)
```

Requires: `pip install flash-attn`

## Inference Optimization

### Merging for Production

After training, merge the adapter into the base model to eliminate adapter overhead:

```python
merged = model.merge_and_unload()
merged.save_pretrained("merged_model")
tokenizer.save_pretrained("merged_model")
```

### GGUF Export (for llama.cpp)

After merging, convert to GGUF for efficient CPU/GPU inference:

```bash
# Using llama.cpp's convert script
python convert_hf_to_gguf.py merged_model --outfile model.gguf --outtype q4_k_m
```

### vLLM Inference with Adapters

```python
from vllm import LLM

llm = LLM(
    model="meta-llama/Llama-3.1-8B",
    enable_lora=True,
    max_lora_rank=64,
)

# Use LoRA adapter during inference
from vllm import SamplingParams
from vllm.lora.request import LoRARequest

output = llm.generate(
    ["prompt text"],
    SamplingParams(temperature=0.7),
    lora_request=LoRARequest("adapter", 1, "path/to/adapter"),
)
```

## Training Recipes

### Instruction Tuning

```python
# Best practices for instruction tuning
config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
# LR: 2e-4, Epochs: 2-3, Batch: 4-8
# Use SFTTrainer with chat template formatting
```

### Code Generation

```python
# Larger rank for code — more complex patterns
config = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
# LR: 1e-4, Epochs: 3-5, Batch: 2-4
# Include function signatures and docstrings in training data
```

### Conversational / Chat

```python
# Standard rank, focus on attention layers
config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
# LR: 2e-4, Epochs: 2-3, Batch: 4
# Ensure multi-turn format with proper chat template
```
