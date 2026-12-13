<div align="center">

<img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/photoagent-cat.webp" width="92" alt="PhotoAgent painter cat">

# PhotoAgent

**Exploratory Visual Aesthetic Planning with Large Vision Models**

[![ICML 2026 Oral](https://img.shields.io/badge/ICML_2026-Oral-663399)](https://proceedings.mlr.press/v306/yao26r.html)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://mdyao.github.io/PhotoAgent/)
[![arXiv:2602.22809](https://img.shields.io/badge/arXiv-2602.22809-b31b1b.svg)](https://arxiv.org/abs/2602.22809)
[![Hugging Face Paper](https://img.shields.io/badge/Hugging_Face-Paper-ffbb33)](https://huggingface.co/papers/2602.22809)
[![Hugging Face Model](https://img.shields.io/badge/Hugging_Face-UGC_Reward_7B-ffbb33)](https://huggingface.co/Mingde/PhotoAgent-UGC-Reward-7B)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

| Original (`Iter 0`) | `Iter 1` · Tone & Exposure | `Iter 2` · Sky & Atmosphere | `Iter 3` · Final Selection |
| :---: | :---: | :---: | :---: |
| <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/paper/canton_iter0.webp" width="190" alt="Canton Tower Iter 0 original"> | <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/paper/canton_iter1.webp" width="190" alt="Canton Tower Iter 1"> | <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/paper/canton_iter2.webp" width="190" alt="Canton Tower Iter 2"> | <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/paper/canton_iter3.webp" width="190" alt="Canton Tower Iter 3 final"> |

<p align="center"><sub>Autonomous multi-round paper trajectory (Canton Tower) — see interactive before/after sliders, reframing demos, and more real paper results on the <a href="https://mdyao.github.io/PhotoAgent/">Project Page</a>.</sub></p>

PhotoAgent edits real photos the way a careful photo editor does. It **perceives** the photo,
**plans** candidate edits with a VLM (plus Monte Carlo tree search in the paper preset),
**executes** them with a selected tool (OpenCV/PIL, FLUX Kontext, Step1X-Edit, GPT-Image, Nano Banana, Qwen-Image-Edit,
Seedream …), **evaluates** every result, and uses the evaluator to accept or revert edits.

```
photo ──► Perceiver (VLM) ──► Planner (MCTS) ──► Executor (tool router) ──► Evaluator ──► accept / revert
              ▲                                                                  │
              └──────────────────────── history / memory ◄───────────────────────┘
```

## Release status

- [x] **Core PhotoAgent framework & paper preset** (`perceive → MCTS plan → execute → evaluate → accept/revert`, CLI, Python SDK, FastAPI server, MCP server, Gradio demo)
- [x] **PhotoAgent Studio — Infinite Canvas workbench** ([`studio/`](studio/README.md), one-command local launch `photoagent-studio`)
- [x] **Public UGC Reward Model weights** (`Qwen2.5-VL-7B` trained with GRPO: [`Mingde/PhotoAgent-UGC-Reward-7B`](https://huggingface.co/Mingde/PhotoAgent-UGC-Reward-7B))
- [x] **Prompt & memory catalog** ([`docs/PROMPT_CATALOG.md`](docs/PROMPT_CATALOG.md), Appendix H)
- [x] **Directory-based benchmark runners** ([`benchmarks/`](benchmarks/): EditBench, EmuEdit, GEdit-Bench, MagicBrush)

## Contents

- [PhotoAgent Studio — Infinite Canvas (recommended)](#photoagent-studio--infinite-canvas-recommended)
- [Quick start (CLI & API, no GPU)](#quick-start-cli--api-no-gpu)
- [Supported models and APIs](#supported-models-and-apis)
- [Use from Python, HTTP, or as an MCP tool](#use-from-python-http-or-as-an-mcp-tool)
- [Paper setting (local models)](#paper-setting-local-models)
- [Configuration](#configuration)
- [Benchmarks](#benchmarks)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## PhotoAgent Studio — Infinite Canvas (recommended)

For interactive photo editing, we recommend starting with **PhotoAgent Studio** ([`studio/`](studio/README.md)) — a local infinite-canvas workbench with **no extra dependencies and no GPU required**:

```bash
git clone https://github.com/mdyao/PhotoAgent.git && cd PhotoAgent
pip install -e .
photoagent-studio --no-auth --open      # opens http://127.0.0.1:8805/#studio
```

- **Visual multi-round editing tree**: drop in any photo and watch PhotoAgent branch candidate edits into canvas nodes, compare any two nodes with split-view/loupe zoom, re-run from any node, or export the final image.
- **Built-in Switch Hub (no hand-editing YAML)**: add any combination of OpenAI, Gemini (Nano Banana), Claude, OpenRouter, DashScope (Qwen), Volcengine Ark (Seedream), fal.ai, Pika, or custom OpenAI-compatible relays (OneAPI / NewAPI / LibTV) directly in the browser with custom model names.
- **Works immediately with zero API keys**: local CPU lossless tools (Lightroom-style color grading, 19 film 3D LUTs, smart crop/horizon leveling, 2× detail upscale, and in-process MCTS CPU proxies) run in `< 0.3s` out of the box.
- **Private local state & personal taste memory**: uploads, SQLite projects, and learned aesthetic preferences (from starring/exporting/explicit rules) stay strictly local under `~/.cache/photoagent/studio` (`$PHOTOAGENT_STUDIO_HOME`). Manage CLI preference rules anytime with `photoagent memory prefer "Keep portrait skin natural" --scene portrait`. For non-loopback access, omit `--no-auth` to require the generated local access token.

## Quick start (CLI & API, no GPU)

```bash
git clone https://github.com/mdyao/PhotoAgent.git && cd PhotoAgent
pip install -e .                 # Python >= 3.10; API mode needs no PyTorch
cp .env.example .env             # then put ONE key in .env, e.g. OPENAI_API_KEY
photoagent doctor                # shows which models / editors were detected
photoagent edit examples/inputs/input1.png -o out.png
photoagent edit examples/inputs/input2.png "warmer evening light, remove the clutter" -o out2.png
```

API mode sends photos and prompts to the configured providers. Several editors may run
in parallel, and retries can incur additional charges. Intermediate cascade PNGs may be cached
under `$PHOTOAGENT_HOME` (default `~/.cache/photoagent`); optional preference logging
(`orchestration.dpo_log_path`) is off by default, relocates relative paths under
`$PHOTOAGENT_HOME`, and respects explicit absolute paths only when you configure them.
PhotoAgent auto-loads `.env` / `.env.local` from the working directory; run from trusted
directories or set `PHOTOAGENT_NO_DOTENV=1` (recommended for servers). Use photos you may
share and keep caches, logs, and sidecars private. `photoagent doctor` checks local
configuration only. Exit code 1 means no VLM was selected from the environment. For an edit,
exit code 3 means that the agent saved a result without accepting a change.

Example output (abridged)

```
Saved out.png | score 0.612 -> 0.684 (+0.072) | 2 edit(s) applied via geom_crop, gpt_image1
Trajectory: R1 composition (geom_crop) +0.033 [kept] -> R2 color_grade (gpt_image1) +0.039 [kept]
Edit history: out.photoagent.json
Full log:     out.photoagent.log
```

- With only a language-model key (for example Anthropic), PhotoAgent still edits with its
  built-in OpenCV/PIL tools: exposure, contrast, color grading, sharpening and cropping.
  Add any image-editing key (OpenAI, Gemini, fal.ai, BFL, DashScope, Ark, Pika, or a custom
  OpenAI-compatible relay) to unlock generative edits such as relighting, object removal and
  background changes.
- `--gear`: `light` (subtle polish) → `standard` (everyday retouch, default for `api`) →
  `vivid` (secondary cleanup & stronger light) → `bold` (livelier pose / non-human props);
  `none` follows your instruction or edits autonomously (default for `paper`).
- `--quality`: `fast` (1 round, lowest cost), `balanced` (default), or `best` (extra round
  with 2 parallel candidates).
- The default `api` preset runs iterative edits without a style filter or one-shot pass.
  Use `--style auto` or `--style warm_film` to add color guidance. Use `--config retouch`
  for editorial/social-photo scene recipes, automatic styling and one-shot candidates on standard,
  vivid and bold.
- `photoagent batch ./photos -o ./edited` reports progress on stderr and counts edited,
  unchanged and failed files. It continues after bad inputs and exits 1 if any file failed.
- Single edits exit 3 when no edit survives evaluation. The saved original can still be
  re-encoded. EXIF orientation is applied before editing. For matching aspect ratios
  (within 2%), results are resized to the input dimensions by default. Upscaling cannot
  recover detail lost in a lower-resolution edit.
- `*.photoagent.json` records the ordered `trajectory`, retained tools and usage. `edits_applied` includes
  the chosen holistic edit. `n_rounds` counts retained agent rounds. After a gear fallback,
  `previous_attempt` retains the first round history and usage covers both attempts. Logs and sidecars
  can contain instructions and model responses. Treat them as private.
- `--max-rounds` limits each agent pass. A holistic pass, a gentler gear retry, or a router
  fallback can add requests. Cost estimates use `config/pricing.yaml` (`estimated_usd` counts
  succeeded calls; `max_estimated_usd` also includes failed attempts; unpriced custom/relay
  models are excluded from both totals, so actual charges can exceed the estimate).

## Supported models and APIs

**Vision-language model** (perceiver, judge, planner) — `provider: auto` picks the first key found:

| Provider | Env var | Default model |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` (+ `OPENAI_API_BASE` for any compatible gateway) | `gpt-6-luna` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| Google Gemini | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` |
| OpenRouter | `OPENROUTER_API_KEY` | `openai/gpt-6-luna` |
| Azure OpenAI | `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT` | `gpt-6-luna` (deployment name) |
| Alibaba Qwen (DashScope) | `DASHSCOPE_API_KEY` | `qwen-vl-max` |
| Volcengine Ark / Doubao | `ARK_API_KEY` | `doubao-seed-1-6-vision-250815` |
| Zhipu GLM-V | `ZHIPUAI_API_KEY` | `glm-4.5v` |
| SiliconFlow, xAI, Together, Groq | `SILICONFLOW_API_KEY`, `XAI_API_KEY`, `TOGETHER_API_KEY`, `GROQ_API_KEY` | see `photoagent doctor` |
| Local: Ollama / vLLM / LM Studio / SGLang | `PHOTOAGENT_VLM_PROVIDER=ollama` or `vllm` (+ `OLLAMA_BASE_URL` / `VLLM_BASE_URL`) | `qwen2.5vl:7b` / `Qwen2.5-VL-7B-Instruct` |
| Local in-process (paper) | `--config paper` | `Qwen/Qwen3-VL-8B-Instruct` |

To force a provider or model, set `PHOTOAGENT_VLM_PROVIDER=anthropic` and `PHOTOAGENT_VLM_MODEL=...`.
See [CONTRIBUTING.md](CONTRIBUTING.md) to register a provider and configure auto-detection.

**Image-editing tools** (catalog: [`config/editors_catalog.yaml`](config/editors_catalog.yaml)):

| Tool | Name in config | Needs |
|---|---|---|
| OpenCV / PIL global adjustments, crop and reframe | `cv2`, `geom_crop` | nothing |
| OpenAI GPT-Image (`gpt_image1` defaults to `gpt-image-2.6-flare`, overridden by `OPENAI_IMAGE_MODEL`; `gpt_image2` pins `gpt-image-2.6-sunburst`) | `gpt_image1`, `gpt_image2` | `OPENAI_API_KEY` |
| Nano Banana (Gemini 3.1 Flash Image) / Pro (Gemini 3 Pro Image) | `nano_banana`, `nano_banana_pro` | `GEMINI_API_KEY` |
| FLUX.1 Kontext [pro] via fal.ai / via BFL | `fal_flux_kontext` / `flux_kontext_api` | `FAL_KEY` / `BFL_API_KEY` |
| Qwen-Image-Edit via fal.ai / via DashScope | `fal_qwen_image_edit` / `qwen_image_edit_api` | `FAL_KEY` / `DASHSCOPE_API_KEY` |
| Seedream 4.0 via fal.ai / via Ark | `fal_seedream` / `seedream` | `FAL_KEY` / `ARK_API_KEY` |
| Qwen-Image-Edit-2511, FLUX.2 edit, Seedream 4.5, Nano Banana Pro via fal.ai | `fal_qwen_image_edit_2511`, `fal_flux2_edit`, `fal_seedream_4_5`, `fal_nano_banana_pro` | `FAL_KEY` |
| Pika API (Nano Banana 3 / 2.1) | `pika_api`, `pika_nano_banana_2_1` | `PIKA_API_KEY` |
| Custom OpenAI-compatible relay (OneAPI / NewAPI / LibTV / …) | `model_type: openai_compat` (or `libtv`) | `PHOTOAGENT_CUSTOM_EDIT_BASE_URL` + `PHOTOAGENT_CUSTOM_EDIT_API_KEY` |
| Pre-wired gateway profiles (`examples/configs/openai_gateway.yaml`) | `gateway_*` | `OPENAI_API_BASE` + `OPENAI_API_KEY` (explicit gateway URL required) |
| Custom fal.ai or Replicate image-edit models matching `(image/image_url, prompt)` payload | `model_type: fal` / `replicate` | `FAL_KEY` / `REPLICATE_API_TOKEN` + `pip install replicate` |
| Local: FLUX.1 Kontext [dev], FLUX.2 [klein] 4B / 9B, Step1X-Edit, Qwen-Image-Edit 2509 / 2511, Z-Image, LongCat, BAGEL, ICEdit | `flux`, `flux2`, `flux2_klein_9b`, `step1x`, `qwen_image_edit`, `qwen_image_edit_2511`, `zimage_*`, `longcat`, `bagel`, `icedit` | GPU + `pip install -e ".[local]"` (Step1X needs `.[paper]`) |

Editors without a key are skipped automatically. To add an editor, add an entry to the catalog
and list its name under `editor.exec_editor.enabled_editors`.

### Custom OpenAI-compatible relays

To connect any third-party OpenAI-compatible relay (such as OneAPI, NewAPI, or LibTV) with your
own model names, set three lines in `.env` alongside your VLM key. One comma-separated list
registers every listed model in the `api` execution pool:

```dotenv
PHOTOAGENT_CUSTOM_EDIT_BASE_URL=https://relay.example.com/v1
PHOTOAGENT_CUSTOM_EDIT_API_KEY=
PHOTOAGENT_CUSTOM_EDIT_MODELS=nano-banana-3,gpt-image-2.6-flare,flux-kontext-pro
```

Custom relays use Bearer authentication on public HTTPS endpoints (no redirects) and default to
`/images/edits`. For relays that return edited images through `/chat/completions`, or to mix
multiple gateways, declare individual profiles in a YAML overlay:

```yaml
extends: config/presets/api.yaml  # save in the repository root
editor:
  custom_models: []
  exec_editor:
    enabled_editors: [relay_edit, relay_chat, cv2, geom_crop]
    fallback_editor: cv2
  exec_editors:
    - name: relay_edit
      model_type: openai_compat
      api_config: {model: nano-banana-3}
    - name: relay_chat
      model_type: openai_compat
      api_config: {model: vendor/custom-v2, use_chat_completions: true}
retouch:
  holistic_gears: []
```

Ready-to-edit templates for common setups live under [`examples/configs/`](examples/configs/)
(`openai_gateway.yaml`, `libtv_and_custom_relay.yaml`, `pika_nano_banana.yaml`, `claude_fal.yaml`,
`local_ollama.yaml`). Run `photoagent doctor` to verify detected credentials without making a
paid request.

## Use from Python, HTTP, or as an MCP tool

**Python**

```python
from photoagent import PhotoAgentService, EditRequest

agent = PhotoAgentService(config_path="api")          # or "retouch", "paper", "full", or a YAML path
res = agent.edit(EditRequest(input_path="in.jpg", output_path="out.png",
                             prompt="soft morning light", gear="standard"))
print(res.initial_score, res.final_score, res.edits_applied, res.sidecar_path)
```

**HTTP server**

```bash
pip install -e ".[server]" && photoagent-server        # http://127.0.0.1:8000/docs
curl -F file=@in.jpg -F prompt="soft morning light" http://127.0.0.1:8000/v1/edit
```

The HTTP server is for trusted local use. It has no authentication. Results and sidecars
remain in the system temporary directory. The MCP server can read and write local paths.
Keep these interfaces private.

**MCP server** for Claude Code, Claude Desktop, Cursor, ChatGPT and other MCP hosts:

```bash
pip install -e ".[mcp]"
claude mcp add photoagent -- photoagent-mcp            # Claude Code
# other hosts: {"mcpServers": {"photoagent": {"command": "photoagent-mcp"}}}
```

It exposes `edit_photo(image_path, instruction, gear)`, which returns a summary and a preview
image, and `photoagent_status()`.

**Web demo**: `pip install -e ".[demo]" && photoagent-demo` gives a before/after slider and the
edit history. **Agent Skill**: copy [`skills/photoagent`](skills/photoagent/SKILL.md) into
`~/.claude/skills/` (or your agent's skills folder) so coding agents know how to drive the CLI.

**Docker (API by default)**

From the repository root, run `docker compose -f deploy/docker-compose.yml run --rm --build photoagent doctor`.
Compose mounts the checkout so PhotoAgent can read the local `.env` and write outputs.
The build excludes credentials and example media. For a local GPU image, build with
`docker build -f deploy/Dockerfile --build-arg EXTRAS=paper -t photoagent-paper .`
and use `docker run --gpus all` on an NVIDIA-enabled Docker host.

## Paper setting (local models)

The `paper` preset ([`config/presets/paper.yaml`](config/presets/paper.yaml)) uses
a local Qwen3-VL-8B perceiver, MCTS (depth 3, up to 20 simulations per round, 3 rounds), the paper's tools
(OpenCV/PIL, FLUX.1 Kontext [dev], Step1X-Edit), and the evaluator
(1.0·CLIP + 2.0·LAION-aesthetic + 2.0·ImageReward + 0.8·UGC-reward) / 5.8.

```bash
pip install -e ".[paper]"                 # requires Git and a compatible PyTorch installation
# Accept the FLUX.1-Kontext-dev terms on Hugging Face and set HF_TOKEN in your environment.
export PHOTOAGENT_UGC_MODEL_PATH=Mingde/PhotoAgent-UGC-Reward-7B
photoagent models plan --config paper                 # VLM + editors (~117 GB full HF snapshots, before evaluators)
photoagent models download --config paper             # evaluator weights load separately
photoagent edit photo.jpg -o out.png --config paper   # autonomous; no instruction needed
```

For independent runs, set `PHOTOAGENT_HOME` to a fresh directory for each run.
The release requires an overall gain above 0.0025 and uses greedy UGC decoding.
LAION and ImageReward use each model’s `score()` preprocessing from `imscore`.
[Appendix C of the preprint](https://arxiv.org/pdf/2602.22809) reports temperature 0.7
and top-p 0.9 for UGC generation. These settings differ, so scores may vary.
BRISQUE has zero weight here. To report it, install `pip install -e ".[brisque]"`
(a C++ compiler may be required).

Models are placed automatically across the visible GPUs (perceiver, editors and evaluator on
separate cards when there are enough; FLUX falls back to CPU offload when a card is short of
memory). Use `CUDA_VISIBLE_DEVICES` to choose GPUs.

### UGC reward model

The paper preset uses the public GRPO reward model
[`Mingde/PhotoAgent-UGC-Reward-7B`](https://huggingface.co/Mingde/PhotoAgent-UGC-Reward-7B)
or a running vLLM server. Set `PHOTOAGENT_UGC_MODEL_PATH=Mingde/PhotoAgent-UGC-Reward-7B` so
Transformers loads the checkpoint and its processor on first use. For local weights, set
`PHOTOAGENT_UGC_MODEL_PATH` to an absolute directory or a path starting with `./`. For a
three-metric ablation, disable `ugc.enabled` in both `evaluator` and
`evaluator.simple_evaluator` (report ablation scores separately).

You can also serve the reward model in a separate vLLM environment:

```bash
vllm serve Mingde/PhotoAgent-UGC-Reward-7B --served-model-name ugc-reward-7b --host 127.0.0.1 --port 8000
```

In the PhotoAgent shell, set `PHOTOAGENT_UGC_VLLM_URL=http://127.0.0.1:8000/v1`.
The evaluator uses that server in place of loading another copy of the weights.
Use `PHOTOAGENT_UGC_VLLM_MODEL` to change the served name and `PHOTOAGENT_UGC_VLLM_KEY`
if the server requires authentication.

## Configuration

| Preset | Use | Hardware |
|---|---|---|
| `api` (default, easy-to-use version) | hosted VLM + hosted editors + OpenCV/PIL; pairwise VLM judge with a faithfulness check; gears tuned for everyday photos | CPU, one API key |
| `retouch` | API editing with scene recipes, color styling and holistic candidates | CPU, API keys |
| `paper` | paper ensemble and MCTS, with the release settings above | GPU(s), local weights |
| `full` (`multimodal_config.yaml`) | expanded tool pool and evaluator | several GPUs, `.[local,brisque]` plus tool-specific dependencies |

**How the `api` preset differs from the paper setting**

The default preset ranks proposals with a VLM and compares the original and edited
photos with a pairwise judge. It checks for changes to people, animals and scene details.
These checks can miss errors. Even `light` permits small crops, and `bold` allows pose
changes. See [the gear prompts](config/edit_gears_easy.yaml). To opt into the additional
InsightFace `buffalo_l` face identity guard (non-commercial research license — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), install `pip install -e ".[faces]"` and
explicitly set `evaluator.face_identity.enable: true`.

`PhotoAgentService` runs (CLI `edit`, HTTP API, MCP) record time, API calls and estimated cost in
`*.photoagent.json` (prices in `config/pricing.yaml`; direct `benchmarks/` runs invoke the agent
directly and record evaluator metrics in `report.json`). Setting `routing.allow_api: false` or
`PHOTOAGENT_API_OFFLINE=1` disables hosted image editors (including `retouch` holistic passes and
cloud scene/style selection); use a local perceiver and local evaluator (such as `--config paper`)
if you also want zero cloud VLM planning/judging calls.

Select a preset with `--config <name>` or `PHOTOAGENT_CONFIG=<name>`. Your own YAML can inherit
from a preset and change only what differs:

```yaml
# my.yaml
extends: config/presets/api.yaml        # path relative to this file
perceiver: {provider: anthropic}
evaluator:
  aesthetic_vlm: {provider: anthropic}
  pairwise_judge: {provider: anthropic}
retouch: {holistic_gears: []}
editor:
  custom_models: []
  exec_editor: {enabled_editors: [fal_qwen_image_edit, cv2, geom_crop]}
```

`photoagent edit in.jpg -o out.png --config my.yaml`

## Benchmarks

The [runners](benchmarks/) take locally prepared PNG and UTF-8 instruction pairs
(`NAME.png`, `NAME.txt`, optional `NAME.ref.png` for style scoring). No datasets are
bundled. These scripts summarize PhotoAgent evaluator scores on your samples. They do
not implement the benchmarks' official scoring protocols or reproduce the PARA table.

```bash
photoagent benchmark magicbrush --input ./pairs --config api --limit 5
python -m benchmarks.build_md
```

Choose `magicbrush`, `gedit`, `editbench` or `emuedit`. Use a separate output directory
for each run. The default is `bench_outputs/<name>/`. Check `n_ok` and `failures` in
`report.json`. A seed controls local random generators only. API mode makes billable
requests and reports a pairwise overall score. For the four-term ensemble use `--config paper`.

## Repository layout

```
photoagent/
  agent.py               closed loop: perceive → plan → execute → evaluate → accept/revert
  providers.py           one client for OpenAI / Claude / Gemini / OpenRouter / Qwen / Ollama / vLLM …
  sub_agents/
    instruction.py       Perceiver (VLM proposes atomic edits)
    search.py            Planner (MCTS)
    hybrid_editor.py     Executor: routing over the tool library
    editor_registry.py   tool adapters (local diffusion, hosted APIs, OpenCV/PIL)
    hosted_image_editors.py  fal.ai / DashScope / Ark / Pika
    execution_api_editors.py OpenAI / Gemini / BFL / OpenAI-compatible relays
    evaluation*.py       Evaluator (CLIP, LAION aesthetic, ImageReward, UGC reward, VLM judge)
    memory.py            editing history, episodic/archetype memory and tool statistics
    user_preference_memory.py  per-scene personal aesthetic taste learning & explicit rules
  cli.py  service.py  api_server.py  mcp_server.py  doctor.py
studio/                  PhotoAgent Studio: infinite-canvas workbench + Switch Hub (`photoagent-studio`)
config/                  presets, editor catalog, gears
tests/                   unit tests + end-to-end tests against an offline mock API
```

Development: `pip install -e ".[dev]" && ruff check . && python -m pytest -q tests`.
The end-to-end tests run the full agent against [`tests/mock_api_server.py`](tests/mock_api_server.py)
and need no keys or GPU.

## Citation

See the [ICML proceedings](https://proceedings.mlr.press/v306/yao26r.html) and
[arXiv preprint](https://arxiv.org/abs/2602.22809).

```bibtex
@inproceedings{pmlr-v306-yao26r,
  title     = {{P}hoto{A}gent: Exploratory Visual Aesthetic Planning with Large Vision Models},
  author    = {Yao, Mingde and You, Zhiyuan and Tam, King Man and Wang, Menglu and Xue, Tianfan},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {147757--147787},
  publisher = {PMLR},
  year      = {2026},
  note      = {ICML 2026 Oral},
  eprint    = {2602.22809},
  archivePrefix = {arXiv},
  url       = {https://proceedings.mlr.press/v306/yao26r.html}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Model weights downloaded at runtime keep their own licenses. In
particular, FLUX.1 [dev] models are non-commercial. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
