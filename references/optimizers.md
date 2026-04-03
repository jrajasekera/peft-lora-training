# Optimizer Comparison

## The Three Main Options

### Prodigy (Recommended for Beginners)

An adaptive optimizer that automatically finds the right learning rate. Set LR to 1.0 and let it figure out the rest.

**Pros:**
- No learning rate tuning needed
- Good results out of the box
- Forgiving of parameter mistakes

**Cons:**
- Slightly higher VRAM than AdamW
- Less control for advanced users
- May need separate installation (`pip install prodigyopt`)

**When to use:** First training runs, when you don't want to tune LR, prototyping.

### AdamW (Standard, Reliable)

The most widely used optimizer in deep learning. Requires manual learning rate selection but offers full control.

**Pros:**
- Well-understood behavior
- Extensive documentation and community knowledge
- Works with every backend

**Cons:**
- Requires LR tuning (1e-4 is a good starting point)
- Sensitive to LR choice — wrong LR wastes a training run

**When to use:** Production runs, when you've already found good hyperparameters, refinement.

### Lion (Advanced, Low VRAM)

A newer optimizer that uses sign-based updates, requiring less memory than AdamW.

**Pros:**
- Lower VRAM usage than AdamW or Prodigy
- Can produce sharp, high-quality results

**Cons:**
- Very sensitive to LR (needs 3-10x lower than AdamW)
- Less forgiving of mistakes
- Less community experience

**When to use:** VRAM-constrained setups, advanced users who enjoy tuning.

## Comparison Table

| Aspect | Prodigy | AdamW | Lion |
|--------|---------|-------|------|
| Ease of use | Easy | Moderate | Hard |
| LR tuning needed | No (set to 1.0) | Yes | Yes (very sensitive) |
| VRAM usage | Moderate-High | Moderate | Low |
| Training speed | Moderate | Fast | Fast |
| Result quality | Good | Good-Excellent | Good-Excellent |
| Documentation | Growing | Extensive | Limited |
| Recommended for | Beginners | Intermediate+ | Advanced |
| Typical LR | 1.0 | 1e-4 to 5e-4 | 1e-5 to 3e-5 |

## Decision Flow

```
First time training?
  → Prodigy

Know your hyperparameters?
  → AdamW

VRAM is tight and you're comfortable tuning?
  → Lion

Not sure?
  → Prodigy first, then switch to AdamW for refinement
```

## Backend Compatibility

| Optimizer | Kohya | SimpleTuner | ai-toolkit | HF Transformers |
|-----------|-------|-------------|------------|-----------------|
| Prodigy | Yes (separate install) | Yes (built-in) | Yes | Yes (separate install) |
| AdamW | Yes | Yes | Yes | Yes |
| Lion | Yes | Yes | Limited | Yes (separate install) |

## LLM-Specific Notes

For LLM fine-tuning with HuggingFace Transformers/TRL:

- **AdamW** is the default and most tested
- **Paged AdamW** (`paged_adamw_8bit`) is recommended for QLoRA to reduce memory
- **Prodigy** works but needs `pip install prodigyopt` and custom optimizer class
- **8-bit AdamW** (`adamw_bnb_8bit`) is a good middle ground for memory savings

```python
# Paged AdamW for QLoRA
from trl import SFTConfig

training_args = SFTConfig(
    optim="paged_adamw_8bit",
    learning_rate=2e-4,
    # ...
)
```
