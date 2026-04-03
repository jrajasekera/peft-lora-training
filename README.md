# PEFT & LoRA Training Skill

An agent skill providing comprehensive guidance for parameter-efficient fine-tuning (PEFT) of both **large language models** and **image generation models**.

## What This Skill Covers

- **LoRA / QLoRA / AdaLoRA** fine-tuning for LLMs (Llama, Mistral, GPT-2, etc.)
- **LoRA training** for image models (SDXL, Pony, Flux)
- Dataset preparation and captioning methodology
- Training parameter selection and optimizer comparison
- VRAM estimation and hardware planning
- Evaluation methodology and failure diagnosis
- Advanced PEFT techniques (DoRA, LoRA+, rsLoRA, LoftQ)

## Installation

### Hermes Agent

```bash
hermes skills install jrajasekera/peft-lora-training/skills/peft-lora-training
```

### Manual

Copy the `skills/peft-lora-training/` directory into your agent's skills directory:

```
your-project/
  .claude/skills/peft-lora-training/
    SKILL.md
    skill.yaml
    references/
      ...
```

## Structure

```
skills/peft-lora-training/
  SKILL.md              # Main skill instructions
  skill.yaml            # Metadata
  references/
    lora-fundamentals.md        # What LoRA is, how it works
    peft-methods.md             # Comparison of PEFT methods
    dataset-preparation.md      # Dataset curation and quality
    captioning-guide.md         # Style-aware captioning for image models
    parameters-guide.md         # Every training parameter explained
    optimizers.md               # Optimizer comparison and selection
    vram-estimation.md          # VRAM calculation methodology
    evaluation.md               # How to evaluate results
    failure-modes.md            # Symptom-to-fix diagnosis
    advanced-techniques.md      # DoRA, AdaLoRA, LoRA+, multi-adapter
    troubleshooting.md          # Common issues and solutions
```

## License

MIT
