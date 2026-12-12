<p align="center">
  <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/static/showcase/photoagent-cat.webp" width="96" alt="PhotoAgent Mascot" />
</p>

<h1 align="center">PhotoAgent</h1>
<h3 align="center">PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2602.22809"><img src="https://img.shields.io/badge/ICML%202026-Oral-82402c?style=for-the-badge" alt="ICML 2026 Oral" /></a>&nbsp;
  <a href="https://mdyao.github.io/PhotoAgent/"><img src="https://img.shields.io/badge/Project-Page-1f4e79?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" /></a>&nbsp;
  <a href="https://arxiv.org/abs/2602.22809"><img src="https://img.shields.io/badge/arXiv-2602.22809-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv" /></a>&nbsp;
  <a href="https://huggingface.co/papers/2602.22809"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-ffd21e?style=for-the-badge" alt="Hugging Face Paper" /></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32?style=for-the-badge" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="https://mdyao.github.io/">Mingde Yao</a><sup>1,5</sup>&nbsp;&nbsp;
  <a href="https://zhiyuanyou.github.io/">Zhiyuan You</a><sup>1</sup>&nbsp;&nbsp;
  King-Man Tam<sup>4</sup>&nbsp;&nbsp;
  Menglu Wang<sup>3</sup>&nbsp;&nbsp;
  <a href="https://tianfan.info/">Tianfan Xue</a><sup>1,2,5</sup>
</p>

<p align="center">
  <sup>1</sup>MMLab, CUHK&nbsp;&nbsp;
  <sup>2</sup>Shanghai AI Lab&nbsp;&nbsp;
  <sup>3</sup>USTC&nbsp;&nbsp;
  <sup>4</sup>Institute of Science Tokyo&nbsp;&nbsp;
  <sup>5</sup>CPII under InnoHK
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/teaser.jpg" width="100%" alt="PhotoAgent autonomous photo editing teaser" />
</p>

> **Where Aesthetic Intent Becomes Visual Reality.** PhotoAgent turns everyday photos into professionally edited results through exploratory visual aesthetic planning — no step-by-step prompts required. One goal, one click, autonomous enhancement.

---

## News & Release Roadmap

- **ICML 2026 Oral**: *PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models* has been accepted as an **Oral** presentation at ICML 2026!
- **Project Page**: Our interactive [Project Page](https://mdyao.github.io/PhotoAgent/) is live with drag-to-compare paper results, interactive Reframe demos, the Canton Tower multi-round trajectory, and magnified detail inspection.

**Release Checklist**
- [x] Paper ([arXiv:2602.22809](https://arxiv.org/abs/2602.22809)) & [Interactive Project Page](https://mdyao.github.io/PhotoAgent/)
- [ ] Research Codebase: MCTS aesthetic planner, VLM perceiver prompts & structured Action Memory (Appendix details), and multi-metric evaluator
- [ ] Artifacts on Hugging Face: **UGC-Edit Dataset** (~7,000 photos), **1,017-Photo Editing Benchmark**, and **GRPO UGC Reward Model** (`Qwen2.5-VL`)
- [ ] **PhotoAgent Studio**: Local interactive canvas interface with plug-and-play tool routing

---

## Paradigm: From Human-in-the-loop to Agent-in-the-loop

Traditional photo editing demands domain expertise, tool selection across fragmented filters/models, and exhausting trial-and-error. PhotoAgent replaces this fragile **human-in-the-loop** pipeline with an autonomous **agent-in-the-loop** system — perceiving, planning, executing, and evaluating in a closed loop until the result converges.

<p align="center">
  <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/photoagent_loop.png" width="100%" alt="Human-in-the-loop vs Agent-in-the-loop paradigm" />
</p>

---

## Key Highlights

| | Feature | Description |
|:---:|:---|:---|
| 🔄 | **Closed-loop Planning** | Perceive–plan–execute–evaluate cycle with visual feedback and revert-on-regression — never blind single-shot edits. |
| 🌳 | **Exploratory MCTS Planner** | Monte Carlo Tree Search simulates multi-step trajectories in a lightweight low-resolution approximation environment to avoid short-sighted or irreversible edits. |
| 🧠 | **Action Memory & History** | Maintains editing history across iterations to prevent repeated operations, avoid conflicting edits, and converge cleanly. |
| 🎯 | **Fine-Grained Scene Awareness** | Classifies 6 photographic scenes (*Portrait, Landscape, Urban & Architecture, Food & Product, Low-light & Night, Indoor & Still Life*) to activate scene-specific prompts and tool preferences. |
| 🛠 | **Plug-and-Play Rich Toolset** | Orchestrates any editing backend as a building block — `GPT-Image-1`, `FLUX.1 Kontext`, `Step1X-Edit`, `Nano Banana`, `ZImage`, and lossless OpenCV/PIL operators. |
| 📐 | **UGC-Oriented Evaluation** | Combines no-reference IQA, CLIP alignment, ImageReward, and a `Qwen2.5-VL` reward model trained with GRPO on **UGC-Edit** (~7,000 real user photos). |

---

## How PhotoAgent Works

PhotoAgent formulates autonomous photo editing as a **long-horizon decision-making** problem with four closed-loop components:

```text
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│   ┌───────────┐    ┌──────────┐    ┌──────────┐    ┌─────────────┐
│   │ Perceiver │───▶│ Planner  │───▶│ Executor │───▶│  Evaluator  │
│   │  (VLM)    │    │  (MCTS)  │    │  (Tools) │    │  (Ensemble) │
│   └───────────┘    └──────────┘    └──────────┘    └──────┬──────┘
│         ▲                                                  │
│         └──────────── Action Memory + Feedback ────────────┘
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

| Step | Component | Role |
|:---:|:---|:---|
| **1** | **Perceiver** | VLM (e.g., `Qwen3-VL`) classifies the scene, reads Action Memory, and proposes *K* diverse atomic actions (supports both zero-prompt autonomous and user-guided editing). |
| **2** | **Planner** | MCTS explores multi-step trajectories via UCT selection, expansion, low-resolution simulation, and backpropagation to select the top-*K* actions. |
| **3** | **Executor** | Executes selected actions with traditional operators (cropping, color/tone) or generative models (`FLUX.1 Kontext`, `Step1X-Edit`, `GPT-Image-1`, etc.) and keeps the best candidate. |
| **4** | **Evaluator** | Weighted ensemble combining CLIP (`1.0`), aesthetic quality (`2.0`), ImageReward (`2.0`), and the GRPO-trained UGC reward model (`0.8`). Reverts to the previous state if no candidate improves the score. |

---

## Results

### Real Paper Examples (Input → Output)

<table>
  <tr>
    <td align="center"><b>Input</b></td>
    <td align="center"><b>Output</b></td>
    <td align="center"><b>Input</b></td>
    <td align="center"><b>Output</b></td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img1-i.jpg" width="180" alt="Temple input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img1-o.jpg" width="180" alt="Temple output" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img2-i.jpg" width="180" alt="Sunset input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img2-o.jpg" width="180" alt="Sunset output" /></td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img3-i.jpg" width="180" alt="Cafe input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img3-o.jpg" width="180" alt="Cafe output" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img4-i.jpg" width="180" alt="Campus sunset input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img4-o.jpg" width="180" alt="Campus sunset output" /></td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img5-i.jpg" width="180" alt="Speaker input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img5-o.jpg" width="180" alt="Speaker output" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img6-i.jpg" width="180" alt="Staircase input" /></td>
    <td><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/results/img6-o.jpg" width="180" alt="Staircase output" /></td>
  </tr>
</table>

<p align="center"><i>Explore 14 interactive before/after comparisons, Reframe animations, and magnified detail inspection on the <a href="https://mdyao.github.io/PhotoAgent/">Project Page</a>.</i></p>

### Multi-Iteration Autonomous Trajectory (Canton Tower)

<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/intermediate/fig1-1.png" width="190" alt="Original" /><br/><sub><b>00 · Original</b><br/>Overcast sky, flat tones</sub></td>
    <td align="center">→</td>
    <td align="center"><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/intermediate/fig1-2.png" width="190" alt="Iteration 1" /><br/><sub><b>01 · Color &amp; Tone</b><br/>Blue sky restored</sub></td>
    <td align="center">→</td>
    <td align="center"><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/intermediate/fig1-3.png" width="190" alt="Iteration 2" /><br/><sub><b>02 · Atmosphere</b><br/>Flying birds added</sub></td>
    <td align="center">→</td>
    <td align="center"><img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/intermediate/fig1-4.png" width="190" alt="Iteration 3" /><br/><sub><b>03 · Final Polish</b><br/>Depth &amp; tonal balance</sub></td>
  </tr>
</table>

---

## UGC-Edit Dataset & GRPO Reward Model

<p align="center">
  <img src="https://raw.githubusercontent.com/mdyao/PhotoAgent/main/images/dataset.png" width="100%" alt="UGC-Edit dataset and GRPO reward model training pipeline" />
</p>

| Component | Details |
|:---|:---|
| **UGC-Edit Dataset** | ~7,000 authentic user-generated photos curated from LAION Aesthetic and RealQA via two-stage VLM (`Qwen3-VL`) filtering + human verification, normalized to a unified 1–5 aesthetic scale. |
| **UGC Reward Model** | Initialized from `Qwen2.5-VL` and trained with **Group Relative Policy Optimization (GRPO)** over relative group rankings; generalizes to external PARA with `0.756` (aesthetic) / `0.770` (content) SRCC. |
| **Editing Benchmark** | **1,017** real-world photographs spanning portraits, landscapes, urban/architecture, food, everyday objects, and low-light/night scenes. |

---

## Citation

If you find PhotoAgent helpful in your research, please cite our ICML 2026 Oral paper:

```bibtex
@inproceedings{yao2026photoagent,
  title         = {PhotoAgent: Exploratory Visual Aesthetic Planning with Large Vision Models},
  author        = {Yao, Mingde and You, Zhiyuan and Tam, King-Man and Wang, Menglu and Xue, Tianfan},
  booktitle     = {International Conference on Machine Learning (ICML)},
  year          = {2026},
  note          = {Oral},
  eprint        = {2602.22809},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

This project is released under the [MIT License](LICENSE).
