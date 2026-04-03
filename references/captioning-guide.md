# Captioning Guide for Image LoRAs

## Why Captions Matter

Captions tell the model what each training image contains. Without good captions, the model has to guess — and it usually guesses wrong. Bad captions are the second most common cause of failed LoRAs (after the content-style problem).

## The Two-Layer Approach

Every caption should describe two layers:

### Layer 1: Content
What is depicted — the subject, setting, action, and objects.

Questions to answer:
- What is the main subject?
- Where are they / what's the setting?
- What are they doing?
- What notable objects are present?

### Layer 2: Style
How it's depicted — the artistic techniques and visual qualities.

Questions to answer:
- What medium is this? (oil paint, watercolor, digital, photo, etc.)
- What's the brushwork/rendering like? (loose, precise, textured, smooth)
- What's the color palette? (warm, cool, muted, saturated, limited)
- What's the lighting? (dramatic, soft, directional, flat)
- What's the composition? (centered, rule of thirds, asymmetric)
- What's the edge treatment? (sharp, soft, lost edges)
- What's the overall texture? (smooth, gritty, grainy)
- What's the atmosphere/mood? (serene, tense, dreamy, stark)

## Caption Formats by Base Model

### Pony V6 XL — Booru Tags
Comma-separated keywords, ordered by importance.

```
ohwx_style, 1girl, standing, forest, dappled lighting, oil painting, loose brushwork, warm palette, soft edges, dreamy atmosphere
```

### SDXL — Tags or Short Phrases
Can use tags, short phrases, or a hybrid.

```
ohwx_style, a woman standing in a forest, dappled sunlight filtering through trees, oil painting style, loose expressive brushwork, warm earthy color palette, soft diffused edges
```

### Flux — Natural Language
Full sentences describing the image naturally.

```
ohwx_style, A woman stands in a sun-dappled forest clearing, light filtering through the canopy above. The scene is rendered in an oil painting style with loose, expressive brushwork and a warm earthy palette. Edges are soft and diffused, creating a dreamy atmosphere.
```

## Caption Structure Template

```
{trigger_word}, {content_description}, {style_description}
```

1. **Trigger word first** — always at the start, always present
2. **Content next** — what's in the image
3. **Style last** — how it's rendered

## Token Limits

| Model | Encoder | Practical Limit |
|-------|---------|----------------|
| SDXL / Pony | CLIP | ~77 tokens |
| Flux | T5 | ~256 tokens |

Stay within these limits. Tokens beyond the limit are ignored.

## Captioning Workflow

1. **Set the trigger word** — choose something unique and memorable
2. **Caption 5 samples** — do a few by hand first
3. **Review with the user** — present the 5 samples and get feedback on accuracy and style
4. **Adjust approach** based on feedback
5. **Batch the rest** — caption remaining images using the established approach
6. **Quality check** — verify all captions pass the quality gate

## Quality Gate

Every caption must pass these checks:

- [ ] **Trigger word present** — at the start of every caption
- [ ] **Minimum length** — at least 30 tokens
- [ ] **Style coverage** — mentions at least 2 style categories (medium, palette, lighting, brushwork, composition, atmosphere)
- [ ] **No hallucination** — doesn't describe things not in the image
- [ ] **Correct format** — matches the base model's expected format

## VLM-Assisted Captioning

When using a vision-language model (VLM) to assist with captioning, use two separate passes:

### Pass 1: Content Description
Prompt the VLM to describe only what is depicted — subject, setting, action, objects. No style commentary.

### Pass 2: Style Description
Prompt the VLM to describe only the artistic/technical qualities — medium, brushwork, palette, lighting, composition, texture, atmosphere. No content repetition.

Then combine: `{trigger_word}, {pass_1_output}, {pass_2_output}`

## What NOT to Include in Captions

| Don't Include | Why |
|--------------|-----|
| Quality tags ("masterpiece", "best quality") | These bias training toward certain outputs |
| Negative descriptions ("no watermark") | Model doesn't process negation well during training |
| Artist names | Ethical concerns; use trigger words instead |
| Vague descriptors ("beautiful", "nice") | Too subjective, adds noise |
| File metadata | Irrelevant to visual content |

## Examples

### Character LoRA Caption
```
sks_person, a woman with short red hair and green eyes, wearing a blue jacket, sitting at a cafe table, smiling, outdoor setting, natural daylight photography, shallow depth of field, warm tones
```

### Style LoRA Caption
```
ohwx_style, a cat sleeping on a windowsill, afternoon sunlight streaming in, watercolor painting, wet-on-wet technique, soft pastel palette with touches of warm gold, loose undefined edges, translucent layered washes, peaceful contemplative mood
```

### Object LoRA Caption
```
xyz_chair, a modern minimalist chair with wooden legs and a curved back, placed on a hardwood floor, studio lighting from the left, clean white background, product photography style, sharp focus throughout
```
