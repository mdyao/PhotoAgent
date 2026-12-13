# Contributing

```bash
git switch code
pip install -e ".[dev]"
ruff check .
python -m pytest -q tests          # no API keys or GPU needed; e2e tests use tests/mock_api_server.py
```

Core tests run without PyTorch. Use `.[server,mcp,dev]` for server integration and
`.[local]` for local models. Step1X requires `.[paper]`. Avoid posting keys, private
prompts, signed URLs or unredacted logs in issues.

## Adding a vision-language provider

If the provider has an OpenAI-compatible `chat/completions` endpoint, add one `ProviderSpec`
line to `PROVIDERS` in `photoagent/providers.py` (name, base URL, key env vars, default model).
If it should be auto-detected, also add it to `AUTO_ORDER`. Add a resolve test to
`tests/test_providers.py`.

## Adding an image editor

1. If the API is new, implement an editor class with `edit(image, action) -> PIL.Image` that
   raises on failure (never return the input unchanged). Hosted APIs go in
   `photoagent/sub_agents/hosted_image_editors.py`. Register its `model_type` in
   `MODEL_TYPE_ADAPTERS` (`editor_registry.py`).
2. Add a profile to `config/editors_catalog.yaml`: `name`, `model_type`, `op_strengths`,
   `cost_tier`, `quality_tier`, `api_config`.
3. Enable it in a preset or your own config under `editor.exec_editor.enabled_editors`.
4. Add a mock route to `tests/mock_api_server.py` and a test in `tests/test_providers.py`.

## Changing algorithm behaviour

Anything that changes results under `--config paper` should sit behind a config flag so the
paper setting stays unchanged.
