---
name: photoagent
description: Edit or beautify real photographs with PhotoAgent (perceive, plan, edit, evaluate; keeps edits accepted by the configured evaluator). Use when the user wants a photo retouched, relit, re-graded, cleaned up, recomposed or generally "made better", for one image or a folder.
---

# PhotoAgent

PhotoAgent is installed as the `photoagent` CLI (and optionally the `photoagent-mcp` MCP
server). It looks at a photo, proposes small edits, applies them with the best available
tool, scores each result, and keeps only edits accepted by the configured evaluator.

## Before the first edit

From the `code` branch, install with `pip install -e .` for API use. No PyTorch is
required. Run `photoagent doctor` to check environment settings. Have the user configure
keys locally in `.env` or the shell. Never ask them to paste keys into chat. A local
Ollama or vLLM server can also provide the VLM. Confirm the photo may be sent to all configured hosted VLM and image-editing providers
before running in API mode (multiple configured editors can receive the image). Image-editing
keys (OpenAI, Gemini, FAL_KEY, BFL_API_KEY, DASHSCOPE_API_KEY, ARK_API_KEY) unlock generative
edits. Without them only global adjustments and crops are possible.

## Editing

```bash
photoagent edit IN.jpg -o OUT.png                              # general beautification
photoagent edit IN.jpg "warmer light, remove the bin" -o OUT.png
photoagent edit IN.jpg -o OUT.png --gear light                  # light | standard | vivid | bold
photoagent edit IN.jpg "only straighten and crop" -o OUT.png --gear none
photoagent batch ./photos -o ./edited --instruction "consistent warm film look"
```

- Choose `--gear` from the user's wording. Use `light` for "subtle" or "natural", `vivid` or
  `bold` for "dramatic" or "make it pop", and `none` when they give an exact instruction and
  want nothing else changed.
- Exit code 0 means the output was saved. Exit code 3 means no edit was accepted by the
  evaluator, so the original image was saved (possibly re-encoded): suggest a more specific
  instruction or a stronger gear. Exit code 2 means a setup problem; the message says what to fix.
- `OUT.photoagent.json` lists every round's instruction, tool, score and accept/reject
  decision. Summarize it for the user instead of guessing what changed.
- Show the user OUT.png next to the input before claiming the edit is good.

## Presets

`--config api` (default: hosted models, CPU) · `--config paper` (local models as in the
paper, GPU, `pip install -e ".[paper]"` and UGC weights) · or a YAML file with `extends: config/presets/api.yaml`.
