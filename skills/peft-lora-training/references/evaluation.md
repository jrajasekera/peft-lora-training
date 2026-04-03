# Evaluation Methodology

## LLM Evaluation

### Quick Evaluation

1. **Generate responses** to a set of test prompts not seen during training
2. **Compare** with base model responses qualitatively
3. **Check for regressions** — does the model still handle general tasks?

### Systematic Evaluation

| Method | What It Measures | When to Use |
|--------|-----------------|-------------|
| Manual review | Subjective quality, style, tone | Always — most important |
| Perplexity | How "surprised" the model is by text | Domain adaptation |
| MMLU / benchmarks | General knowledge retention | Checking for catastrophic forgetting |
| Task-specific metrics | Accuracy, F1, BLEU, ROUGE | Task-specific fine-tuning |
| A/B comparison | Preference between versions | Choosing between checkpoints |

### Checkpoint Comparison

Save checkpoints during training and compare:
- Early checkpoints (1/3 of training) — may be underfitted
- Mid checkpoints (1/2 of training) — often the sweet spot
- Late checkpoints (full training) — may be overfitted

The best checkpoint is rarely the last one.

---

## Image LoRA Evaluation

### The Weight Grid

Generate test images at multiple LoRA weights to find the sweet spot:

| Weight | Typical Effect |
|--------|---------------|
| 0.3 | Whisper — very subtle influence |
| 0.5 | Hint — noticeable but gentle |
| 0.7 | Sweet spot for most LoRAs |
| 0.9 | Strong — may show artifacts |
| 1.0 | Maximum — overfitting artifacts likely visible |

Generate the same prompt at each weight to see the progression.

### Typical Sweet Spots by Type

| LoRA Type | Sweet Spot Range | Notes |
|-----------|-----------------|-------|
| Style | 0.5-0.8 | Higher weights risk artifacts |
| Character | 0.7-1.0 | Identity needs stronger weights |
| Object | 0.6-0.9 | Depends on concept complexity |
| Concept | 0.4-0.7 | Abstract concepts need subtlety |

### What to Look For

#### Style Fidelity
- Does the color palette match the training examples?
- Is the brushwork/rendering style correct?
- Does the composition feel right?
- Is the lighting characteristic preserved?
- Are edge treatments consistent?

#### Quality Preservation
- Any face distortion or anatomical errors?
- Color banding or gradient artifacts?
- Unnatural artifacts not in training data?
- Loss of fine detail?
- Pose collapse (limbs in wrong positions)?

#### Generalization
- Does it work with different subjects (not just training subjects)?
- Does it handle different compositions?
- Does it work with different lighting descriptions?
- Can it combine with other LoRAs without breaking?

### Standardized Test Prompts

Use consistent prompts across all evaluations for fair comparison.

**Style LoRA test prompts:**
1. A simple subject: `{trigger}, a single red apple on a wooden table`
2. A landscape: `{trigger}, a mountain lake at sunset with pine trees`
3. A portrait: `{trigger}, portrait of an elderly person with weathered features`
4. An action scene: `{trigger}, a cat leaping through tall grass`
5. An interior: `{trigger}, a cozy reading nook with a window and bookshelves`

**Character LoRA test prompts:**
1. Default pose: `{trigger} standing, neutral expression, simple background`
2. Different angle: `{trigger} profile view, looking to the side`
3. Different expression: `{trigger} smiling, happy, warm lighting`
4. Different outfit: `{trigger} wearing formal attire, studio lighting`
5. Different setting: `{trigger} sitting at a desk, office background`

### Decision Framework

After evaluation, categorize the result:

| Verdict | Symptoms | Action |
|---------|----------|--------|
| **Ready** | Good quality across weights 0.5-0.8, generalizes well | Ship it |
| **Needs tuning** | Partially works but some prompts fail | Adjust parameters, try earlier checkpoint |
| **Overtrained** | Copies training images, artifacts at reasonable weights | Reduce epochs, lower LR, try earlier checkpoint |
| **Undertrained** | Trigger word barely affects output | More epochs, higher LR, check captions |
| **Dataset issue** | Inconsistent behavior, wrong concepts learned | Revisit dataset quality and captions |

### Multi-LoRA Combining

When testing with multiple LoRAs:

| Total Weight | Expected Behavior |
|-------------|-------------------|
| < 1.0 | Safe — all LoRAs will be subtle |
| 1.0 - 1.5 | Usually fine — some blending |
| > 1.5 | Quality degrades — artifacts likely |

### Flux-Specific Notes

Flux models are more sensitive to LoRA weights:
- Start testing at lower weights (0.2-0.3)
- Sweet spot is often 0.3-0.6 (lower than SDXL)
- Artifacts appear at lower weights than SDXL
