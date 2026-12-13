# PhotoAgent Studio (Infinite Canvas)

Interactive infinite-canvas workbench for PhotoAgent: drag in photos, watch multi-round editing trees branch across nodes, compare any two states with split-view and zoom, and manage multiple API providers or local CPU tools from one visual **Switch Hub**.

## Quick start

After `pip install -e .` from the repository root (no extra packages or GPU required):

```bash
# Single-user local launch (opens http://127.0.0.1:8805/#studio directly)
photoagent-studio --no-auth --open
```

Or launch with token authentication enabled (recommended whenever exposing beyond solo loopback):

```bash
photoagent-studio --open
```

You can also run directly without installing the console script:

```bash
python studio/run.py --no-auth --open
```

## What works out of the box

- **Zero-key local CPU tools**: lossless tone/color adjustments, 19 film 3D LUTs, smart crop & horizon leveling, 2x detail upscale, and in-process MCTS exploration proxies run locally in `< 0.3s` without a GPU or API key.
- **Visual Switch Hub (multi-provider APIs)**: click the provider switcher in Studio to add OpenAI, Gemini (Nano Banana), Anthropic Claude, OpenRouter, DashScope (Qwen), Volcengine Ark (Seedream), fal.ai, Pika, or any OpenAI-compatible relay (OneAPI / NewAPI / LibTV) with custom model IDs.
- **Personal Aesthetic Preference Memory**: starring favorites, exporting results, or deleting disliked candidates automatically updates your local taste profile per scene (`$PHOTOAGENT_STUDIO_HOME/state/user_preferences.json`), and you can inspect, pause, reset, or add explicit rules anytime from the top-bar preference dialog (or via `photoagent memory prefer` in the CLI).
- **Isolated local storage**: uploaded photos, thumbnails, and SQLite project state default to `$PHOTOAGENT_HOME/studio` (`~/.cache/photoagent/studio`) so running Studio never modifies the repository directory. Override with `PHOTOAGENT_STUDIO_HOME`, `PHOTOAGENT_STATE_DIR`, or `PHOTOAGENT_DATA_DIR`.

## Useful options

```bash
photoagent-studio --help
photoagent-studio --host 127.0.0.1 --port 8805 --no-auth --open
```

> Security note: `--no-auth` is strictly restricted to loopback (`127.0.0.1`, `localhost`, `::1`). Visitor API keys entered in the browser stay in tab memory and request memory only; keep local state/data directories private.
