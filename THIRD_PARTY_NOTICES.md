# Third-party code, dependencies, and models

PhotoAgent's own source code is MIT-licensed ([`LICENSE`](LICENSE)). PhotoAgent does
**not** vendor third-party model weights or upstream model repositories. Install-time
Python packages are declared in [`pyproject.toml`](pyproject.toml); external code and
model weights listed below are fetched **at runtime only if you explicitly enable them**
and remain subject to their respective upstream licenses. Review all applicable upstream
terms before commercial use.

## Runtime-downloaded model code and checkpoints

| Component | Upstream source | License / terms (verify upstream) |
|---|---|---|
| BAGEL runtime integration (`bagel` editor; clones `ByteDance-Seed/Bagel` to `third_party/BAGEL` and loads `ByteDance-Seed/BAGEL-7B-MoT`) | [github.com/ByteDance-Seed/Bagel](https://github.com/ByteDance-Seed/Bagel) ([Apache-2.0 LICENSE](https://github.com/ByteDance-Seed/Bagel/blob/main/LICENSE), [app.py](https://github.com/ByteDance-Seed/Bagel/blob/main/app.py), [inference.ipynb](https://github.com/ByteDance-Seed/Bagel/blob/main/inference.ipynb)), [HF weights](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) | Apache-2.0 (`bagel_bootstrap.py` adapts upstream BAGEL initialization parameters and device placement for PhotoAgent runtime execution; review upstream Apache-2.0 terms) |
| ICEdit runtime integration (`icedit` editor) | [github.com/River-Zhang/ICEdit](https://github.com/River-Zhang/ICEdit) ([repo LICENSE](https://github.com/River-Zhang/ICEdit/blob/main/LICENSE)), [HF Space `RiverZ/ICEdit`](https://huggingface.co/spaces/RiverZ/ICEdit/blob/main/README.md), [MoE LoRA `sanaka87/ICEdit-MoE-LoRA`](https://huggingface.co/sanaka87/ICEdit-MoE-LoRA), [base `FLUX.1-Fill-dev`](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Separate per artifact: GitHub repo carries FLUX.1 [dev] **Non-Commercial** LICENSE; HF Space metadata states MIT; LoRA card states Apache-2.0; required base model `FLUX.1-Fill-dev` is **Non-Commercial** |
| FLUX.1 Kontext [dev] / FLUX.1 Fill [dev] | [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev), [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Gated; FLUX.1 [dev] **Non-Commercial** License |
| FLUX.1 [schnell] | [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | Apache-2.0 |
| FLUX.2 [klein] 4B | [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Apache-2.0 |
| FLUX.2 [klein] 9B | [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | Gated; **Non-Commercial** License |
| Step1X-Edit v1.1 | [Step1X-Edit-v1p1-diffusers](https://huggingface.co/stepfun-ai/Step1X-Edit-v1p1-diffusers) | Apache-2.0 (uses [Step1X Diffusers fork](https://github.com/Peyton-Chen/diffusers/tree/step1xedit)) |
| Qwen3-VL / Qwen-Image-Edit | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Apache-2.0 (see individual model cards) |
| Z-Image / Z-Image-Turbo | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image), [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 (see model cards) |
| LongCat-Image-Edit | [meituan-longcat/LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) | Apache-2.0 (see model card) |
| ControlNet Canny (optional `model_hub`) | [lllyasviel/sd-controlnet-canny](https://huggingface.co/lllyasviel/sd-controlnet-canny) | CreativeML OpenRAIL-M |
| CodeFormer / GFPGAN / Real-ESRGAN (optional specialized adapters, local weights supplied by user) | [CodeFormer](https://github.com/sczhou/CodeFormer), [GFPGAN](https://github.com/TencentARC/GFPGAN), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | CodeFormer is **non-commercial** (S-Lab License 1.0); GFPGAN / Real-ESRGAN are Apache-2.0 / BSD-3-Clause |
| OpenAI CLIP / OpenCLIP | [github.com/openai/CLIP](https://github.com/openai/CLIP), `open-clip-torch` | MIT |
| LAION aesthetic predictor & ImageReward (via `imscore`) | [RE-N-Y/laion-aesthetic](https://huggingface.co/RE-N-Y/laion-aesthetic), [RE-N-Y/ImageReward](https://huggingface.co/RE-N-Y/ImageReward) | Verify upstream model & conversion terms before redistribution or commercial use |
| Torchvision ResNet-18, DINOv2 (`torch.hub`), CLIPSeg, Grounding DINO, SAM2 | `torchvision`, [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined), [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), [SAM2](https://huggingface.co/facebook/sam2-hiera-small) | Code licenses: BSD-3-Clause (`torchvision`), Apache-2.0 (`dinov2`, `Grounding DINO`, `SAM2`), MIT (`CLIPSeg`); pretrained checkpoint/weight terms vary per upstream model card — verify each before commercial use |
| InsightFace `buffalo_l` (opt-in `.[faces]` extra; disabled by default) | [github.com/deepinsight/insightface](https://github.com/deepinsight/insightface) | **Non-commercial research use only** without a separate commercial license |

## Install-time dependencies vs. runtime downloads

- **Core (`pip install -e .`)**: Python packages only (`Pillow`, `PyYAML`, `numpy`, `requests`,
  `opencv-python-headless`, `openai`, `anthropic`, `huggingface_hub`). No model weights are downloaded
  at install time.
- **Local / Paper extras (`pip install -e ".[local]"` / `.[paper]`)**: adds PyTorch, torchvision,
  Transformers, Diffusers (including the Step1X Diffusers fork for `.[paper]`), OpenCLIP, CLIP, and `imscore`.
  Model weights and optional upstream runtime repos (`BAGEL`, `ICEdit`, `torch.hub` DINOv2) are downloaded
  at runtime when those editors or evaluators are enabled and invoked.
- **Opt-in face identity guard (`pip install -e ".[faces]"`)**: disabled by default; requires
  explicitly setting `evaluator.face_identity.enable: true` (or `evaluator.pairwise.arcface.enable: true`).
- **Forthcoming UGC Reward checkpoint**: will carry its own model card and license separately from
  this repository's MIT code license once published.
- **Hosted APIs** (OpenAI, Anthropic, Google Gemini, Pika, fal.ai, Black Forest Labs, Alibaba Cloud,
  Volcengine Ark, Replicate, and user-configured OpenAI-compatible gateways/relays such as LibTV) are
  governed by each provider's terms of service.
