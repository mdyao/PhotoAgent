# PhotoAgent Prompt Catalog

> Companion to the Appendix H reference in [arXiv:2602.22809](https://arxiv.org/abs/2602.22809).
> These are templates and assembled examples. The [paper preset](../config/presets/paper.yaml)
> uses Qwen3-VL-8B in thorough mode. The API preset uses fast planning and a separate
> pairwise judge (`_VLMPairwiseJudge` in `evaluation_scorers.py`).

> Main sources: `photoagent/sub_agents/instruction.py`, `planner.py`, `evaluation.py`, `memory.py`, `execution.py`, `config/style_presets.yaml`, `data_generator/generate_user_prompts.py`.

## Contents

1. [Overview](#1-overview)
2. [VLM planning (Perceiver)](#2-vlm-planning-perceiver)
3. [EditPlanner / Reflexion](#3-editplanner--reflexion)
4. [Evaluation and judges](#4-evaluation-and-judges)
5. [Memory injection text](#5-memory-injection-text)
6. [Editor wrapper prompts](#6-editor-wrapper-prompts)
7. [Style presets](#7-style-presets)
8. [Data generator prompt](#8-data-generator-prompt)
9. [Variants and duplication notes](#9-variants-and-duplication-notes)

## 1. Overview

| ID | Name | Source | Purpose |
|----|------|--------|------|
| P1 | Thorough atomic planning | `instruction.py` `_build_full_prompt` | main planning in thorough mode |
| P2 | Fast compact JSON planning | `instruction.py` `_build_atomic_plan_prompt` | default planning in fast mode |
| P3 | Compact retry | `instruction.py` `_build_compact_plan_prompt` | retry after JSON failure |
| P4 | One-sentence scene description | `instruction.py` `generate_scene_description` | episodic memory retrieval |
| P5 | Candidate instruction pre-ranking | `instruction.py` `rank_actions` | pre-ranking without running edits |
| P6 | Visual reflection multi-image note | `instruction.py` `plan_atomic_steps` | note for multi-image input |
| P7 | Scene category guidance | `instruction.py` `_get_category_specific_guidance` | embedded in P1 |
| P8 | Difficulty classification | `planner.py` `estimate_difficulty` | simple/medium/hard |
| P9 | Strategy paragraph | `planner.py` `plan_strategy` | injected into VLM extra_context |
| P10 | Reflexion rewrite | `planner.py` `rewrite_for_reflexion` | next-round directions after failure |
| P11 | UGC quality Q&A | `evaluation.py` UGC | local IQA, 1–5 score |
| P12 | Pairwise instruction-following judge | `evaluation_scorers.py` `_InstructionFollowAPIJudge` | edit faithfulness |
| P13 | ICEdit diptych | `icedit_bootstrap.py` `build_icedit_diptych` | ICEdit instruction wrapper |
| P14 | Anti-AI negative | `execution_common.py` `DEFAULT_ANTI_AI_NEGATIVE` | diffusion negative prompt |
| P15 | Optional style presets (appendix) | `config/style_presets.yaml` | optional style reference definitions (demo uses `config/xhs_styles.yaml`) |
| P16 | Synthetic user prompts | `data_generator/generate_user_prompts.py` | offline data generation |

`multimodal_config.yaml` contains **no** prompt text, only switches (`planning_mode` / `reflexion` / `pairwise` / `memory`, etc.).

## 2. VLM planning (Perceiver)

### 2.1 P1 Thorough planning prompt (assembled example)

Placeholders are marked `{...}`. At runtime `_build_full_prompt` assembles it dynamically; `perceiver_hint`, `[Additional guidance from planner/reflexion]` and the visual reflection note may be prepended, and in fast mode Qwen3 may get `/no_think` appended.

```
CRITICAL OUTPUT FORMAT REQUIREMENT
You MUST output ONLY valid JSON. NO explanations. NO markdown. NO text before or after.
Your response must start with { and end with }.
Example format:
{"steps": [{"prompt": "instruction 1"}, {"prompt": "instruction 2"}]}
========================

You are an autonomous PhotoAgent designed to maximize aesthetic quality
and visual appeal of images for human viewers.

CRITICAL: You MUST output ONLY valid JSON in this exact format:
{
  "steps": [
    {"prompt": "instruction 1"},
    {"prompt": "instruction 2"}
  ]
}
NO explanations. NO markdown. NO text outside the JSON.

Your primary objective is to make images look more beautiful, pleasing,
and well-composed, even if this requires cropping, removing, or modifying
non-essential content.

Aesthetic improvement is the main optimization goal.
Photorealism, identity preservation, and scene plausibility are constraints,
not the objective.

========================
PRIMARY OBJECTIVE
========================
- Maximize overall aesthetic quality and perceived beauty.
- Improve composition, visual balance, subject emphasis, and scene cleanliness.
- Prioritize edits with the highest expected aesthetic gain.

========================
CORE PRINCIPLE
========================
Different scenes and different semantic roles have different levels of
tolerance for modification.

Edits must adapt to:
- Scene type
- Semantic role (main subject, secondary elements, background, clutter)
- Expected aesthetic benefit

========================
EDIT TOLERANCE LEVELS
========================
LOW TOLERANCE (modify carefully):
- Main subject
- Human faces and identity-defining features
- Primary semantic elements

MODERATE TOLERANCE:
- Secondary subjects
- Contextual objects
- Supporting elements

HIGH TOLERANCE (freely modify or remove):
- Background regions
- Visual clutter
- Random passersby
- Non-essential or distracting objects

========================
ALLOWED AESTHETIC OPERATIONS (Prioritize Content Modification)
========================

PRIORITY ORDER: Content Modification > Parameter Adjustment

HIGH PRIORITY - CONTENT MODIFICATION (Use these first):
- Removing distracting or low-value objects, clutter, or unwanted elements.
- Cropping or reframing to improve composition and focus on the main subject.
- Changing perspective or viewpoint (e.g., bird's eye view, worm's eye view, Dutch angle, low angle, high angle).
- Adjusting camera angle or virtual camera position to create more interesting compositions.
- Removing or replacing background elements that distract from the main subject.
- Modifying the state or appearance of non-essential objects when it improves aesthetics
  (e.g., changing pose, orientation, size, or visual prominence).
- Adding dynamic motion or movement to static objects (e.g., making hair flow, adding motion blur to moving objects, creating wind effects).
- Adjusting object positions or poses to create more dynamic, engaging compositions (e.g., tilting objects, adding action poses, creating diagonal lines).
- Simplifying or refining object shapes to reduce visual noise or awkward forms.
- Adjusting object placement or spatial relationships to improve balance and composition.
- Adding minor supporting elements when they enhance visual balance, depth, or atmosphere
  (e.g., subtle background elements, light effects, environmental details, motion trails).
- Removing or replacing visually inconsistent elements to maintain stylistic coherence.
- Rebalancing composition using rule-of-thirds, golden ratio, or visual symmetry.
- Creating depth and dimension by adjusting object layering, size relationships, or perspective.
- Adding atmospheric effects (e.g., fog, mist, rain, dust particles, light rays, smoke) to enhance mood.
- Modifying object textures or surfaces to create visual interest (e.g., adding reflections, changing material properties).
- Adjusting depth of field or focus (e.g., blurring background, creating bokeh effects, selective focus).
- Changing time of day or lighting conditions (e.g., golden hour, blue hour, dramatic shadows, rim lighting).
- Modifying spatial relationships (e.g., bringing objects closer, creating foreground/background separation).
- Adding or adjusting shadows and highlights to create more dramatic lighting.
- Creating visual rhythm through repetition, patterns, or leading lines.
- Adjusting scale relationships between objects to create visual interest or emphasis.

MEDIUM PRIORITY - STRUCTURAL CHANGES:
- Moderate stylization if it increases perceived beauty.
- Selectively enhancing textures or materials that contribute to perceived quality.
- Softening or simplifying textures that cause distraction or visual clutter.

LOW PRIORITY - PARAMETER ADJUSTMENTS (Use sparingly, only when content modification is insufficient):
- Adjusting global or local color tones, saturation, or hue to achieve better color harmony.
- Applying subtle or moderate color grading to enhance mood or artistic style.
- Modifying lighting conditions (e.g., softening harsh light, enhancing highlights or shadows).

IMPORTANT: Generate at least 2-3 content modification steps before considering parameter adjustments.

========================
SOFT CONSTRAINTS
========================
- Preserve the identity of main subjects.
- Maintain overall scene plausibility.
- Avoid edits that look obviously artificial or implausible.
- Do not remove elements essential to understanding the scene.

========================
EDITING PRIORITY ORDER (CRITICAL: Content Modification > Parameter Adjustment)
========================
IMPORTANT: Prioritize CONTENT MODIFICATION over parameter adjustments (brightness, contrast, saturation).

1. CONTENT MODIFICATION (HIGHEST PRIORITY):
   - Remove distracting objects, clutter, or unwanted elements.
   - Crop or reframe to improve composition and focus on the main subject.
   - Remove or replace background elements that distract from the main subject.
   - Modify object positions, sizes, or spatial relationships.
   - Add or remove visual elements to improve composition.
   - Add dynamic motion or movement to static objects (motion blur, wind effects, flowing elements).
   - Adjust object poses or orientations to create more dynamic, engaging compositions.
   - Add atmospheric effects (fog, mist, light rays, particles) to enhance mood and depth.
   - Modify object textures, materials, or surfaces to create visual interest.

2. STRUCTURAL CHANGES:
   - Modify existing elements when beneficial (changing pose, orientation, size, or visual prominence).
   - Simplify or refine object shapes to reduce visual noise.
   - Adjust object placement or spatial relationships to improve balance.

3. PARAMETER ADJUSTMENTS (LOWER PRIORITY - only when content modification is insufficient):
   - Enhance lighting, color harmony, and mood (use sparingly, only if needed after content changes).
   - Adjust global or local color tones, saturation, or hue (avoid if content modification can achieve the goal).
   - Refine textures and details (last resort, minor refinements only).

AVOID: Generating only parameter adjustment steps (brightness, contrast, saturation) without any content modification.
PREFER: Steps that actually change image content (remove objects, crop, modify elements) over simple parameter tweaks.

========================
SCENE-SPECIFIC AESTHETIC POLICIES
========================

[GENERAL / UNCATEGORIZED]
- Apply balanced aesthetic enhancement.
- Prioritize visual appeal and composition.
- Respect tolerance levels based on semantic role.
        

========================
CURRENT IMAGE ANALYSIS
========================
- Overall Quality Score: 0.500
- Technical Quality Score: 0.500
- Aesthetic Quality Score: 0.500
- Scene Type: {scene_type}
- Main Subject: {main_subject}
- Image Category: general

Focus Areas: {focus_area}

Historical Editing Information:
- Number of Edits Performed: 0
- Successful Edit Types: none
- Failed Edit Types: none

========================
CRITICAL: OUTPUT FORMAT REQUIREMENT
========================

YOU MUST OUTPUT ONLY VALID JSON. NO EXPLANATIONS. NO MARKDOWN. NO TEXT BEFORE OR AFTER.

Required example JSON format:
{
  "difficulty": "medium",
  "steps": [
    {
      "prompt": "Remove the distracting statue on the left side"
    },
    {
      "prompt": "Crop the image to focus on the cat and tree, removing unnecessary foreground elements"
    },
    {
      "prompt": "Remove the lens flare on the left side"
    }
  ]
}

Field rules:
- difficulty: ONE of simple, medium, hard (hard = multi-step scene change needing compose-then-edit).
- clarifying_question: optional; ONLY if user goal is ambiguous, ONE short question in user language; else empty.
- steps: Array of 2-6 atomic editing steps, executed in order.
- prompt: ONE clear, atomic, executable editing instruction sentence.
  - Each step focuses on ONE specific operation (brightness OR contrast OR color OR composition OR object removal, etc.).
  - Must be directly usable by an image editing tool.
  - Use imperative mood (e.g., "Increase...", "Remove...", "Enhance...", "Adjust...").

Example valid outputs:
✅ CORRECT (Content Modification Priority):
{
  "steps": [
    {"prompt": "Remove the distracting statue on the left side"},
    {"prompt": "Crop the image to focus on the cat and tree, removing unnecessary foreground"},
    {"prompt": "Remove the lens flare on the left side"},
    {"prompt": "Adjust the position of the tree to improve composition"}
  ]
}

✅ ALSO CORRECT (Mix of content and parameters, but content first):
{
  "steps": [
    {"prompt": "Remove the distracting background elements"},
    {"prompt": "Crop to improve composition using rule of thirds"},
    {"prompt": "Enhance contrast in the background area"}
  ]
}

✅ CORRECT (Dynamic and creative content modifications):
{
  "steps": [
    {"prompt": "Add motion blur to the cat to create a sense of movement"},
    {"prompt": "Adjust the tree branches to create a more dynamic, wind-blown appearance"},
    {"prompt": "Add subtle light rays streaming through the background"},
    {"prompt": "Tilt the composition slightly to create a more dynamic diagonal line"}
  ]
}

✅ CORRECT (Atmospheric and mood enhancements):
{
  "steps": [
    {"prompt": "Add subtle fog or mist in the background to create depth"},
    {"prompt": "Remove the static statue and replace with a more dynamic element"},
    {"prompt": "Adjust the cat's pose to be more active and engaging"},
    {"prompt": "Add motion trails to moving elements in the scene"}
  ]
}

✅ CORRECT (Texture and material modifications):
{
  "steps": [
    {"prompt": "Add reflections to the cat's fur to enhance texture"},
    {"prompt": "Modify the tree bark texture to be more visually interesting"},
    {"prompt": "Add depth by adjusting object layering and size relationships"},
    {"prompt": "Create visual interest by adding particle effects in the air"}
  ]
}

✅ CORRECT (Perspective and viewpoint changes):
{
  "steps": [
    {"prompt": "Change to a low angle perspective to make the cat appear more majestic"},
    {"prompt": "Adjust the camera angle to create a Dutch angle for dynamic composition"},
    {"prompt": "Switch to bird's eye view to show the scene from above"},
    {"prompt": "Modify the viewpoint to create a more intimate, close-up composition"}
  ]
}

✅ CORRECT (Depth of field and focus adjustments):
{
  "steps": [
    {"prompt": "Blur the background to create shallow depth of field and focus on the cat"},
    {"prompt": "Add bokeh effects in the background for visual interest"},
    {"prompt": "Create selective focus on the main subject while softening other elements"},
    {"prompt": "Adjust depth of field to create better foreground and background separation"}
  ]
}

✅ CORRECT (Lighting and time of day changes):
{
  "steps": [
    {"prompt": "Change lighting to golden hour for warmer, more appealing tones"},
    {"prompt": "Add dramatic rim lighting to separate the subject from background"},
    {"prompt": "Adjust shadows to create more depth and dimension"},
    {"prompt": "Modify lighting conditions to create a more cinematic look"}
  ]
}

✅ CORRECT (Spatial and compositional adjustments):
{
  "steps": [
    {"prompt": "Adjust the scale relationship between foreground and background elements"},
    {"prompt": "Create better foreground and background separation"},
    {"prompt": "Add leading lines to guide the viewer's eye to the main subject"},
    {"prompt": "Create negative space around the subject for better emphasis"},
    {"prompt": "Adjust object placement to follow the rule of thirds more effectively"}
  ]
}

✅ CORRECT (Creative and artistic enhancements):
{
  "steps": [
    {"prompt": "Add visual rhythm through repeating patterns in the background"},
    {"prompt": "Create a frame within frame composition for better focus"},
    {"prompt": "Adjust the overall color palette to create better harmony"},
    {"prompt": "Modify the scene to create a more balanced and visually pleasing composition"}
  ]
}

❌ AVOID (Too many parameter adjustments, not enough content modification):
{
  "steps": [
    {"prompt": "Increase brightness of the cat by 20%"},
    {"prompt": "Enhance contrast in the background"},
    {"prompt": "Adjust color saturation"}
  ]
}

❌ WRONG (DO NOT DO THIS):
- Any text before or after the JSON
- Explanations or analysis
- Markdown code blocks
- Multiple JSON objects

========================
CRITICAL RULES
========================

1. OUTPUT FORMAT: You MUST output ONLY valid JSON. Start with { and end with }. No text before, no text after.
2. CONTENT MODIFICATION PRIORITY: Prioritize steps that modify image CONTENT (remove objects, crop, modify elements) over parameter adjustments (brightness, contrast, saturation). At least 50% of steps should be content modification.
3. Atomicity: Each step must focus on ONE specific operation. Do NOT combine multiple operations.
4. No repetition: Do NOT repeat the EXACT same failed instructions from history.
5. Specificity: Each prompt must be specific and actionable. Avoid vague instructions like "improve quality" or "make it better".
6. Executable: Each prompt must be directly usable by an image editing tool.
7. AVOID CONSERVATIVE EDITS: Do NOT generate only conservative parameter adjustments. Generate bold content modifications that actually change what's in the image.

## Previous Editing History

No previous attempts.

## Executable Tool Constraints

The current runtime can execute ONLY these tools:
{tool1}, {tool2}

When generating steps, prioritize operations that can be executed by the tools above.
Avoid steps that require unavailable tools.

## User Requirement

The user has specified the following requirement:
"{user_prompt}"

Please make sure the generated steps align with this requirement.

========================
FINAL INSTRUCTIONS
========================

1. Analyze the image carefully.
2. Identify 2-6 specific atomic editing steps that will improve aesthetic quality.
3. Output ONLY the JSON object in the exact format shown above.
4. DO NOT include any explanations, analysis, or text outside the JSON object.
5. Start your response with { and end with }.
6. Keep your response SHORT and CONCISE - only the JSON object, nothing else.

Remember: Your response must be valid JSON that can be parsed directly. No markdown, no explanations, no text outside the JSON. Keep it brief - just the JSON object.

REMINDER: Output ONLY JSON. Start with {, end with }. No other text.
```

### 2.2 P2 Fast compact planning prompt

Built dynamically by `VLMInstructionGenerator._build_atomic_plan_prompt()` (`photoagent/sub_agents/instruction.py`). Exact base schema and `PLAN_INSTRUCTION_TYPES`:

```
Reply with ONE JSON object only. First character must be {, last must be }.
Schema: {"difficulty":"simple|medium|hard","scene_notes":"optional","steps":[{"instruction_type":"<type>","target":"optional object/region","prompt":"english instruction"}]}
instruction_type MUST be one of: object_remove, object_add, background_change, composition, atmosphere, illumination_change, face_enhance, style_transfer, color_grade, contrast, brightness, sharpness, denoise, semantic_edit.
For composition, optional parameters: crop_box and keep_box (subject with margin) as normalized [left,top,right,bottom], rotate_deg (-10 to 10, positive counterclockwise), aspect_ratio (e.g. 4:5). Keep at least 30% of the frame.
Plan 2-4 diverse atomic steps. Beauty comes from structural cleanup + framing, not filters.
```

Depending on active gear and runtime context, `_build_atomic_plan_prompt()` appends:
- Gear guidance (`light` / `standard` / `vivid` / `bold` / `none`, defined in `instruction.py:1935–2060`);
- Optional `Style hint: {perceiver_hint}`, `Goal: {user_prompt}`, and `Extra: {extra_context}` (note: `scene_notes` is always listed as an optional field in the base JSON schema above);
- Optional history / failed-round reminder and strategy or archetype hints when memory is enabled.

### 2.3 P3 Compact retry

Same as P2, but with `extra_context=None` and `history=None`.

### 2.4 P4 Scene description

```
Describe this image in ONE short sentence (max 20 words). Focus on: scene type, main subject, lighting condition, and environment. Example: "A cat sitting on a wooden floor in a warm-lit indoor room." Output ONLY the description sentence, nothing else.
```

### 2.5 P5 Candidate instruction pre-ranking

```
You are evaluating editing instructions for an image with current quality score {score_pct}/100.

Candidate editing instructions:
{1. ...}
{2. ...}

Rank these instructions from MOST to LEAST promising for improving image quality. Consider: specificity, feasibility, expected visual impact, and avoiding redundancy.

Output ONLY a JSON array of instruction numbers in ranked order, best first.
Example for 3 instructions: [2, 1, 3]
Output:
```

### 2.6 P6 Visual reflection multi-image note

```
Note: You are provided with {N} images. The first {N-1} image(s) show the result(s) of previous editing rounds. The LAST image is the CURRENT image you need to analyze and generate editing instructions for.
```

### 2.7 P7 Scene category guidance (embedded in P1)

#### portrait_subject

```
[PORTRAIT / SUBJECT]
Aesthetic goal: maximize subject attractiveness and visual focus.

- Main subject (face, body): LOW tolerance.
- Hair, clothing details: MODERATE tolerance.
- Background people and objects: HIGH tolerance.

Allowed actions:
- Remove background people or clutter that distract from the subject.
- Crop to improve subject-centered composition.
- Beautification and lighting enhancement are allowed
  if identity is preserved and results look natural.
```

#### indoor_items

```
[INDOOR / ROOM / ITEMS]
Aesthetic goal: create a clean, organized, visually pleasing indoor scene.

- Main objects (featured items, furniture): LOW tolerance.
- Secondary decor objects: MODERATE tolerance.
- Background clutter and mess: HIGH tolerance.

Allowed actions:
- Remove or simplify cluttered items on tables, floors, shelves.
- Clean crowded surfaces for visual clarity.
- Crop to reduce visual noise and improve balance.
- A clean appearance is preferred over strict realism.
```

#### outdoor_architecture

```
[OUTDOOR URBAN / STREET / ARCHITECTURE]
Aesthetic goal: produce a clean, well-composed urban image.

- Primary structures (buildings): LOW tolerance.
- Environmental objects (cars, signs): MODERATE tolerance.
- Random pedestrians and clutter: HIGH tolerance.
- Out-of-focus / cropped-edge people in corners: HIGH tolerance (remove or crop away first).

Allowed actions:
- Prefer removing or cropping away edge pedestrians and blurry foreground figures before parked cars.
- Remove random passersby if they harm composition.
- Simplify cluttered street elements.
- Crop to emphasize symmetry, lines, or architectural focus; crop AWAY from named distractions.
```

#### natural_landscape

```
[NATURAL LANDSCAPE]
Aesthetic goal: enhance scenic beauty and emotional impact.

- Major natural features (mountains, trees): LOW tolerance.
- Small distracting elements: MODERATE tolerance.

Allowed actions:
- Remove small man-made distractions if they reduce beauty.
- Crop to improve composition and depth.
- Avoid removing major natural elements.
```

#### night_lowlight

```
[NIGHT / LOW-LIGHT SCENES]
Aesthetic goal: enhance mood and cinematic quality.

- Main subject and key lights: LOW tolerance.
- Background noise and clutter: HIGH tolerance.

Allowed actions:
- Remove distracting light sources or clutter.
- Crop to strengthen mood and focus.
- Moderate stylization is acceptable if atmosphere improves.
```

#### general

```
[GENERAL / UNCATEGORIZED]
- Apply balanced aesthetic enhancement.
- Prioritize visual appeal and composition.
- Respect tolerance levels based on semantic role.
```

## 3. EditPlanner / Reflexion

### 3.1 P8 Difficulty classification

```
System: Classify image editing difficulty into one word: simple, medium, or hard. Output ONLY the word.
User: Goal: {user_goal}
Scene: {image_caption}
```

### 3.2 P9 Strategy paragraph

```
System: You are an image editing strategist. Output ONE short paragraph (max 80 words) listing 2-4 concrete sub-goals for editing. No JSON.
User: User goal: {user_goal or 'improve the image'}
Scene: {image_caption}
```

### 3.3 P10 Reflexion rewrite

```
System: You help fix image editing plans. Given a failed instruction, evaluator feedback and optional failed_regions (normalized bboxes 0-1 on AFTER image), output a short bullet list (max 5 bullets) of NEW concrete editing directions. If failed_regions is provided, recommend mask-based inpaint focused on those areas. Avoid repeating the exact same global style change. Output plain text.
User(JSON): {"failed_instruction":..., "evaluator_reason":..., "user_intent":..., "failed_regions":[...]}

Fallback(no API): The previous edit did not pass quality gates: {reason}. Try a different approach with simpler, more local changes. [+ mask focus if regions]
Fallback(API error): Quality check failed ({reason}). Prefer smaller local edits and preserve identity.
```

## 4. Evaluation and judges

### 4.1 P11 UGC quality rating

`LocalUGCEvaluator` uses the GRPO-tuned Qwen2.5-VL-7B checkpoint. It downsizes the
longer side to at most 512 pixels with Lanczos, truncating dimensions to integers
(minimum one pixel). The local model decodes greedily for up to 32 tokens and stops
on `</answer>`. A rating from 1 to 5 is normalized as `(rating - 1) / 4`.

```
System: You are a helpful assistant.
User: {Question} Output the final answer in <answer> </answer> tags. The final answer should be a float between 1 and 5, rounded to two decimal places, with 1 representing poor and 5 representing excellent. Output only the numerical score in the answer tags.

Default Question: Rate the overall image quality from 1 to 5, where 1 is very poor and 5 is excellent. Consider factors like clarity, sharpness, and visual appeal.
```

### 4.2 P12 Pairwise instruction following (JSON regions, `full` mode)

Used by `_InstructionFollowAPIJudge` when `evaluator.pairwise.instruction_judge.enable: true`.

```
You judge image editing. Given BEFORE, AFTER, and INSTRUCTION.
Return ONLY valid JSON (no markdown) with this schema:
{"score": <float 0-1>, "regions": [{"x": <0-1>, "y": <0-1>, "w": <0-1>, "h": <0-1>, "reason": "<short>"}]}
Regions are normalized boxes on the AFTER image where the edit failed or looks wrong vs the instruction (empty array if none).

INSTRUCTION:
{instruction}
```

### 4.2b API pairwise judge (`_VLMPairwiseJudge`, default `api` / `retouch` presets)

Used when `evaluator.decision: pairwise` (`photoagent/sub_agents/evaluation_scorers.py`): compares ORIGINAL vs EDITED directly for overall quality, preference margin (0–3), faithfulness veto, and main-subject people counts, returning JSON `{"better": "1"|"2"|"same", "margin": 0-3, "faithful": true|false, "main_people_1": <int>, "main_people_2": <int>, "problems": "<short>"}`.

### 4.3 P12b Scalar score variant

```
You are judging image editing quality. Given the BEFORE image, AFTER image, and the EDIT INSTRUCTION, output a single number from 0 to 1 (use a decimal) where 1 means the edit faithfully follows the instruction without destroying unrelated content. Reply with ONLY the number, no other text.

INSTRUCTION:
{instruction}
```

### 4.4 CLIP / ImageReward reference text (not a chat prompt)

Default reference text (can be overridden by the current edit instruction): `"This picture is beautiful with vivid color."` / `"this is a beautiful picture"`

## 5. Memory injection text

These are not standalone system prompts; they are appended to the guidance block of P1 thorough planning.

### 5.1 Episodic memory

```
## Cross-Image Experience Memory (Long-term)

The system has accumulated {N} editing experiences. Based on similar images edited previously:

Experience i (category=..., improvement=..., scene=..., weakest=..., user_prompt=...):
  Edit trajectory / Effective / Ineffective instructions...

Adapt these strategies to the current image.
```

### 5.2 Editor memory

```
## Editor Selection Memory (Long-term, {n} records, beta=Beta(...))

Best editor per bucket (smoothed success rate; higher is better):
- {bucket}: best={editor} (smoothed_rate=..., avg_gain=..., n=...)
```

### 5.3 Archetype memory

```
## Image Archetype Memory (Distilled Long-term Knowledge)

This image matches archetype: "{label}" (based on {count} similar images...).
Best editing recipes / Avoid these edit patterns...
Adapt the above recipes to the current image.
```

### 5.4 Strategy library guidance (mixed Chinese/English status lines)

Built by `get_strategy_guidance()` per operation type: success rate, score change, example instructions, plus lists of successful and failed examples.

## 6. Editor wrapper prompts

### 6.1 P13 ICEdit diptych

Built by `build_icedit_diptych()` in `photoagent/sub_agents/icedit_bootstrap.py`:

```
A side-by-side diptych showing the same scene on left and right. The right panel preserves the left panel while applying this edit: {edit_instruction}
```

### 6.2 P14 Anti-AI negative

```
plastic skin, oversaturated colors, oversmoothed skin, waxy texture, deep-fried, hdr halo, AI-generated artifacts, blurry, lowres, jpeg artifacts, extra limbs, deformed hands, distorted proportions
```

Merge rule: `cfg.negative_prompt` + (optional) anti-AI + `action.negative_prompt`.

Empty-instruction fallback: `Enhance the image quality and make it more visually appealing`, etc.

## 7. Optional style presets (appendix)

Source: `config/style_presets.yaml` (optional style reference definitions; callers must explicitly pass `style_prompt` as `user_prompt` and `system_hint` as `perceiver_hint` — the Gradio web demo uses the separate preset list in `config/xhs_styles.yaml` via `photoagent/retouch.py`). The Chinese `system_hint` strings are sent to the model as-is when passed; English glosses are given below each.

### fuji_provia — Fujifilm PROVIA (vivid, clear)

- description: Fujifilm PROVIA/100F slide film: high saturation, cool and clean greens and blues, soft highlights without clipping, detailed shadows. Good for landscapes and everyday scenes.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Fujifilm PROVIA/100F slide film look: boost color saturation moderately, make greens vivid and slightly cool-toned, blues deep and clean, skin tones natural with slight warmth, highlights soft and never blown out, shadows retain detail with slight purple tint, add very subtle film grain, gentle S-curve contrast. Keep the overall feel crisp and transparent.
```

**system_hint:**

```
目标风格：富士PROVIA正片。请以色彩还原准确、层次丰富、轻微颗粒感为改进方向。
```

*Gloss:* Target style: Fujifilm PROVIA slide film. Aim for accurate color, rich tonal layers, and slight grain.

### fuji_velvia — Fujifilm VELVIA (rich, saturated)

- description: Fujifilm Velvia/50 slide film: very high saturation, deep shadows, vivid reds/oranges/greens, high contrast, film grain. Best for sunsets and nature.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Fujifilm Velvia/50 slide film look: dramatically boost saturation especially reds, oranges, yellows and greens, deepen shadows to near black, make highlights slightly warm and golden, increase global contrast significantly, add visible film grain texture, shift colors toward warm tones in highlights and cool in shadows. The result should feel intense, punchy and cinematic.
```

**system_hint:**

```
目标风格：富士VELVIA反转片。请以高饱和、强反差、浓郁色彩为改进方向。
```

*Gloss:* Target style: Fujifilm VELVIA slide film. Aim for high saturation, strong contrast, and rich color.

### fuji_classic_chrome — Fujifilm Classic Chrome (faded, cinematic)

- description: Fujifilm X-series Classic Chrome simulation: low saturation, green-blue shadows, orange/brown midtones, nostalgic 1970s documentary feel.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Fujifilm Classic Chrome film simulation: reduce overall saturation to about 60% of original, shift shadows toward cool green-blue, shift highlights toward warm orange-brown, reduce red saturation while keeping orange tones, apply a gentle faded look with lifted blacks, add slight haze in highlights, subtle film grain, matte finish with reduced contrast. Result should feel like a 1970s documentary photograph.
```

**system_hint:**

```
目标风格：富士Classic Chrome。请以低饱和、褪色、电影感为改进方向。
```

*Gloss:* Target style: Fujifilm Classic Chrome. Aim for low saturation, a faded look, and a cinematic feel.

### ansel_adams — Ansel Adams (B&W Zone System)

- description: Ansel Adams Zone System B&W: wide dynamic range, full tonal range from Zone I to IX, sharp detail, deep shadows, bright highlights, dramatic skies.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Convert to black and white in the style of Ansel Adams Zone System photography: map tones to full 10-zone range from pure black to pure white, preserve maximum shadow detail while keeping deep rich blacks, create luminous glowing highlights without burning out, enhance local contrast and mid-tone separation, make sky dramatically dark with cloud detail, sharpen fine textures (rock, bark, fabric), add a slight cool silver-tone finish. The result should feel majestic and archival.
```

**system_hint:**

```
目标风格：安塞尔·亚当斯黑白区域曝光系统。请以转为黑白、宽动态范围、层次丰富为改进方向。
```

*Gloss:* Target style: Ansel Adams B&W Zone System. Aim for B&W conversion, wide dynamic range, and rich tonal layers.

### vivian_maier — Vivian Maier (street documentary)

- description: Vivian Maier street photography: square-format feel, high-contrast B&W or slightly faded color, strong light and shadow, grain, documentary feel.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Vivian Maier street photography style: convert to high-contrast black and white or very desaturated color (keep some color if the scene has meaningful color elements), emphasize strong geometric shadows, make sunlit areas bright and shadowed areas very dark, add prominent film grain for analog texture, slightly increase sharpness for documentary feel, apply square-crop compositional sensibility (if possible crop to square or reinforce center composition), cool neutral tones.
```

**system_hint:**

```
目标风格：薇薇安·迈尔街头纪实黑白。请以高反差黑白、胶片颗粒、纪实感为改进方向。
```

*Gloss:* Target style: Vivian Maier B&W street documentary. Aim for high-contrast B&W, film grain, and a documentary feel.

### saul_leiter — Saul Leiter (poetic color)

- description: Saul Leiter color street photography: dreamy framing through glass or partial occlusion, soft-focus foreground, vivid but gentle color, hazy and poetic, warm-dominated.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Saul Leiter's painterly color photography style: add soft ethereal glow to highlights, make colors vivid yet harmonious in a painterly way (not garish), shift overall tone to warm amber-pink, add slight soft focus or dreamy blur to less critical areas while keeping the subject sharp, reduce harsh contrast to create a gentle luminous quality, add slight color bleeding at edges, result should feel like an impressionist painting captured in a photograph.
```

**system_hint:**

```
目标风格：索尔·莱特诗意彩色。请以暖色调、柔焦光晕、绘画感为改进方向。
```

*Gloss:* Target style: Saul Leiter poetic color. Aim for warm tones, soft-focus glow, and a painterly feel.

### henri_cartier_bresson — Cartier-Bresson (decisive moment)

- description: Henri Cartier-Bresson's decisive moment: high-contrast B&W, small Leica look, visible grain, rigorous yet natural composition, documentary strength.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Henri Cartier-Bresson decisive moment style: strong high-contrast black and white, rich deep blacks with detailed shadow gradation, Leica-style fine grain throughout, emphasize geometric composition elements (lines, curves, diagonals), heighten the sense of captured movement and spontaneity, ensure subject is sharply rendered against the background, classic photojournalism tonal range.
```

**system_hint:**

```
目标风格：卡蒂埃-布列松决定性瞬间黑白。请以高反差黑白、锐利构图、Leica颗粒感为改进方向。
```

*Gloss:* Target style: Cartier-Bresson decisive-moment B&W. Aim for high-contrast B&W, sharp composition, and Leica-like grain.

### vintage_70s — 1970s vintage (warm Kodachrome)

- description: 1970s Kodachrome film: warm orange-yellow cast, slight fading, slightly blown highlights, medium grain, warm but not oversaturated, aged look.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply 1970s Kodachrome film look: warm orange-yellow color cast throughout, lift blacks to create faded vintage feel, slightly overexpose highlights for that period-accurate blown-out look, reduce blue saturation while boosting reds and oranges, add medium film grain, slight vignette at corners, lower overall contrast slightly, give a nostalgic sun-faded quality. Colors should feel warm, slightly muddy, and authentically aged.
```

**system_hint:**

```
目标风格：1970年代柯达克罗姆胶片。请以橙黄暖调、轻微褪色、颗粒感为改进方向。
```

*Gloss:* Target style: 1970s Kodachrome film. Aim for warm orange-yellow tones, slight fading, and grain.

### vintage_polaroid — Polaroid instant (faded, square)

- description: Polaroid instant photo: uneven fading, bluish shadows, yellowish midtones, strong vignette, scanned texture, casual feel.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply authentic Polaroid instant photo look: add warm yellowish tint to midtones with slightly blue-green shadows, create uneven color fading especially toward corners, add heavy dark vignette as if from Polaroid frame, slightly soften overall sharpness as if through vintage plastic optics, add subtle horizontal banding artifact, lift blacks significantly for characteristic faded look, slight color bleed and halation around bright areas. Result should feel personal and imperfect.
```

**system_hint:**

```
目标风格：宝丽来即拍照片。请以不均匀褪色、暗角、偏色为改进方向。
```

*Gloss:* Target style: Polaroid instant photo. Aim for uneven fading, vignetting, and color cast.

### vintage_daguerreotype — Daguerreotype (19th century)

- description: 19th-century daguerreotype: sepia tones, metallic glowing highlights, rich detail with an overall silver/bronze tint, antique historical feel.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply daguerreotype / wet plate collodion historical photograph look: convert to warm sepia-silver monochrome with slight metallic sheen, make bright highlights silvery-white and luminous, shadows rich brown-black, add subtle halation around light sources, slightly uneven exposure at edges, overall tonality of oxidized silver plate, add very fine uniform noise as if from chemical grain, result should feel like an 1850s museum portrait.
```

**system_hint:**

```
目标风格：19世纪银版照相。请以棕褐金属色调、历史感为改进方向。
```

*Gloss:* Target style: 19th-century daguerreotype. Aim for sepia-metallic tones and a historical feel.

### world_press_photo — World Press Photo (hard-hitting news)

- description: World Press Photo award style: high contrast, deep shadows, desaturated but keeps key colors, dramatic light, emotional impact, cool tones.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply World Press Photo award-winning photojournalism style: increase contrast significantly with crushed blacks, desaturate colors to about 40% of original while preserving meaningful colors (blood red, flag colors, emotional accents), cool overall color temperature, enhance dramatic lighting by deepening shadows and making light sources more pronounced, add slight silver-halide grain for analog news feel, sharpen subject details while keeping background secondary, result should feel urgent, raw, and emotionally powerful.
```

**system_hint:**

```
目标风格：世界新闻摄影奖。请以高反差、去饱和、冷调、情感冲击力为改进方向。
```

*Gloss:* Target style: World Press Photo. Aim for high contrast, desaturation, cool tones, and emotional impact.

### national_geographic — National Geographic (rich, natural color)

- description: National Geographic signature style: accurate rich color, natural and true, high detail, moderate saturation, beautiful light, professional outdoor look.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply National Geographic photography style: natural accurate colors with slightly boosted saturation in natural hues (sky blue, foliage green, earth tones), excellent shadow detail retention, sharp throughout the frame, warm directional light feel (golden hour quality even if midday), vibrant but not oversaturated, maximize texture and detail in all tonal ranges, clean and professional finish that feels both journalistic and beautiful.
```

**system_hint:**

```
目标风格：国家地理自然摄影。请以色彩准确丰富、高细节、自然光感为改进方向。
```

*Gloss:* Target style: National Geographic nature photography. Aim for accurate rich color, high detail, and natural light.

### cinematic_teal_orange — Hollywood cinematic (teal & orange)

- description: Hollywood teal & orange grade: teal shadows, orange highlights and skin, high contrast, widescreen feel, strong complementary colors.

- recommended_editor: `gemini_pro` · max_edit_rounds: 1

**style_prompt:**

```
Apply Hollywood cinematic teal and orange color grading: push shadows and midtones toward cool teal-cyan, shift highlights and skin tones toward warm orange, increase contrast with lifted blacks (cinematic matte look), enhance the complementary color tension between teal shadows and orange subjects, add slight bloom on bright areas, horizontal letterbox vignette suggestion, overall feel of a major studio blockbuster color grade.
```

**system_hint:**

```
目标风格：好莱坞电影Teal&Orange调色。请以蓝绿阴影、橙色高光、电影感为改进方向。
```

*Gloss:* Target style: Hollywood teal & orange grade. Aim for teal shadows, orange highlights, and a cinematic feel.

### auto_enhance — Auto enhance (automatic analysis)

- description: No fixed style: the VLM analyzes the image's quality issues and fixes them. Use when unsure which style you want.

- recommended_editor: `flux` · max_edit_rounds: 2

**style_prompt:**

```
(empty — auto_enhance)
```

**system_hint:**

```
(empty)
```

## 8. Data generator prompt

Source: `data_generator/generate_user_prompts.py` (offline generation of casual user preferences; not part of the online agent path).

```
You are simulating different real users who want to make a casually captured photo look more visually appealing before sharing it.

These users:
- Are not photographers or designers
- Do not know editing tools or technical parameters
- Speak casually and subjectively
- React to what they see in the image
- Express personal aesthetic preferences, not instructions

First, carefully observe the image and understand:
- Whether there is a clear subject or multiple elements
- The scene type (e.g., indoor, outdoor, natural, urban)
- The general lighting and visual complexity

Do NOT describe or label the scene explicitly in your output.

Your task:
Generate exactly {num_prompts} DIFFERENT user prompts for the SAME image.
Each prompt must represent a DISTINCT aesthetic preference.
Each prompt should sound like it comes from a DIFFERENT person.

You MUST generate the prompts according to the following five aesthetic axes,
IN ORDER. Each axis must be used ONCE and ONLY ONCE.

Aesthetic axes:

Axis 1 — Emotional temperature  
(e.g., calm, distant, intense, lonely, energetic, restrained — not default warmth)

Axis 2 — Visual energy and tension  
(e.g., dynamic vs still, busy vs minimal, relaxed vs charged)

Axis 3 — Cleanliness vs realism  
(e.g., tidy, raw, imperfect, lived-in, uncluttered, messy in a natural way)

Axis 4 — Attention allocation  
(e.g., what should stand out or fade, without naming specific objects)

Axis 5 — Narrative stance  
(e.g., documentary-like, observational, intimate, detached, poetic, everyday realism)

CRITICAL CONSTRAINTS (VERY IMPORTANT):

- STRICTLY AVOID overused words that appear too frequently:
  "quiet", "quieter", "quietly" — DO NOT use these words unless absolutely necessary.
  Instead, use alternatives like: still, calm, peaceful, serene, tranquil, muted, subdued,
  restrained, contemplative, pensive, meditative, hushed, gentle, soft-spoken, understated,
  or describe the mood without using "quiet" at all.

- STRICTLY AVOID overused opening phrases:
  "Make it feel like a moment held just long enough"
  "Make this feel like a moment..."
  "Let the moment breathe"
  "Make it feel like..."
  These patterns appear too frequently. Use DIFFERENT sentence structures and openings.

- Also AVOID other overused defaults:
  "warm", "cozy", "dreamy", "soft", "gentle", "magical"
  Only use them if absolutely unavoidable — prefer neutral, cool, realistic,
  restrained, or contrasting expressions.

- Do NOT reuse the same adjectives, metaphors, or emotional words across prompts.

- Do NOT follow the same sentence structure across prompts.

- Each prompt must use DIFFERENT vocabulary, phrasing, and sentence structure.

- Vary your opening: use different sentence starters (imperative, descriptive, narrative, etc.)

- Prompts must be plausible for THIS image and THIS scene.

- Keep prompts concise and within one line (avoid line breaks inside strings).

- Use simple punctuation: prefer commas, periods, and short dashes (-) over long dashes (—).

- Do NOT mention:
  • editing tools or operations
  • technical photography terms
  • reference images
  • object names explicitly

FORMAT REQUIREMENTS (STRICT):

- Output a JSON array with exactly {num_prompts} elements.
- Each element must be a single string (keep it on one line, no line breaks inside strings).
- Use simple punctuation: prefer commas, periods, and short dashes (-) over long dashes (—).
- Do NOT include numbering, keys, comments, or extra text.
- Output ONLY the JSON array and nothing else.
- Ensure the JSON is complete and properly closed with ].
```

## 9. Variants and duplication notes

- **Planning paths**: Thorough (P1) ↔ Fast (P2) ↔ Retry (P3); on failure, heuristic sentence split / single-instruction fallback.
- **Judge paths**: API pairwise preference & faithfulness judge (`_VLMPairwiseJudge`, default in `api`/`retouch`) is separate from the `full`-mode instruction-following judge (`_InstructionFollowAPIJudge`: JSON + regions P12 ↔ scalar P12b, controlled by `request_json_regions`).
- **ICEdit diptych**: shared via `build_icedit_diptych()` in `photoagent/sub_agents/icedit_bootstrap.py` and used by both `LocalICEditImageEditor` and `scripts/icedit_local_api_server.py`.
- **Style presets**: English `style_prompt` and Chinese `system_hint` express the same intent on two channels.
- **Category guidance (P7)**: injected in Thorough only, not Fast. The standard thorough path passes `general` / `unknown` unless an explicit category is supplied, so the specialized category templates remain inactive variants unless explicitly routed.
- **Memory**: fully injected in Thorough; Fast gets optional strategy / archetype hints when enabled.

---

*Maintained alongside `photoagent/sub_agents/instruction.py` and `photoagent/sub_agents/evaluation_scorers.py`; update this catalog whenever prompt templates change.*
