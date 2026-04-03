# Dataset Preparation

## LLM Datasets

### Data Formats

Most LLM fine-tuning uses one of these formats:

**Instruction format (Alpaca-style):**
```json
{
  "instruction": "Summarize the following article",
  "input": "The article text...",
  "output": "A concise summary..."
}
```

**Chat format (ShareGPT-style):**
```json
{
  "conversations": [
    {"from": "human", "value": "What is LoRA?"},
    {"from": "gpt", "value": "LoRA is a parameter-efficient..."}
  ]
}
```

**Completion format:**
```json
{"text": "The full text for continued pre-training..."}
```

### LLM Dataset Quality Checklist

- [ ] Data is in a consistent format (all instruction, all chat, or all completion)
- [ ] No duplicate entries
- [ ] Outputs are high quality and factually correct
- [ ] Sufficient examples for the task (typically 1,000-10,000 for instruction tuning)
- [ ] Balanced across categories/topics if applicable
- [ ] No personally identifiable information (PII) unless intended
- [ ] Tokenized length fits within model's context window

---

## Image LoRA Datasets

### Dataset Size Recommendations

| Training Type | Minimum | Recommended | Sweet Spot | Maximum | Notes |
|--------------|---------|-------------|------------|---------|-------|
| Character | 10 | 15-40 | 20-30 | 60 | Multiple angles, expressions, lighting |
| Style | 15 | 20-100 | 30-50 | 200 | Diverse subjects, consistent technique |
| Object/Concept | 8 | 10-30 | 15-25 | 40 | Varied angles, backgrounds, scales |

**Diminishing returns:** More images beyond the sweet spot rarely improves quality and increases overfitting risk.

### Image Quality Requirements

| Criterion | Minimum | Recommended |
|-----------|---------|-------------|
| Resolution | 768x768 | 1024x1024 |
| Format | PNG or JPG | PNG (lossless) |
| Corruption | None | None |
| Watermarks | None | None |
| Text overlays | None | None |

### The Content-Style Problem

**This is the #1 reason style LoRAs fail.**

If all your training images share the same subject (e.g., all portraits of the same person), the model cannot distinguish between *what* is being depicted (content) and *how* it's depicted (style). The result: a LoRA that only generates that one subject, not the intended style.

**Solution: Subject Diversity**

For style LoRAs, ensure your dataset has:
- At least 3 different subject categories (people, landscapes, objects, etc.)
- 2+ different color palettes
- 2+ different compositions (close-up, wide, etc.)
- 2+ different lighting conditions

**When diversity isn't possible:**
- Use regularization images (generic images without trigger word, at 1:1 ratio with training images)
- Be very precise in captions to separate content from style
- Accept that the LoRA may be more limited in scope

### Image Curation Methodology

1. **Start with everything** — gather all candidate images
2. **Remove bad images** — blurry, corrupted, watermarked, too low resolution
3. **Remove duplicates** — near-identical images waste training capacity
4. **Assess diversity** — check coverage across subject, pose, lighting, color, composition
5. **Trim to target size** — remove the weakest images until you hit your target count
6. **Verify balance** — no single category should dominate (e.g., 80% portraits, 20% landscapes)

### Image Scoring Criteria

Prefer images that are:
- **Sharp** over soft/blurry
- **Clean** over watermarked/text-overlaid
- **Full resolution** over upscaled/below training resolution
- **Representative** of the target style over atypical
- **Unique** over redundant with other images in the set

### Red Flags to Remove

| Issue | Why It's Bad |
|-------|-------------|
| Heavy JPEG artifacts | Model learns compression artifacts as style |
| Screenshots with UI elements | Model learns UI as part of the concept |
| Collages/grids | Multiple images confuse the model |
| Very similar images | Wasted capacity, increases overfitting |
| Watermarks/signatures | Model learns to reproduce watermarks |
| Extreme aspect ratios | Training resolution mismatch |

### Dataset Folder Structure

**Kohya sd-scripts format:**
```
dataset/
  {repeats}_{name}/
    image1.png
    image1.txt      # Caption file
    image2.png
    image2.txt
```
Example: `10_mystyle/` means each image is repeated 10 times per epoch.

**Flat format (SimpleTuner, ai-toolkit):**
```
dataset/
  image1.png
  image1.txt
  image2.png
  image2.txt
```

Caption files are `.txt` files with the same name as the image, placed alongside it.

### Regularization Images

**When to use:**
- Limited subject diversity in training images
- Character LoRA where identity is bleeding into unrelated generations
- Style LoRA where content is being learned instead of style

**How they work:**
- Generic images (from the base model or similar) without the trigger word
- Teach the model what "normal" looks like so it only learns the difference
- Typical ratio: 1:1 with training images
- Place in a separate folder with 1 repeat (e.g., `1_regularization/`)
