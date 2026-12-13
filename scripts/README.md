# Scripts

Run from the repository root. Use `pip install -e .` for API mode and config merging,
`.[local]` for local models, `.[paper]` for Step1X, and `.[local,server]` for ICEdit
with its upstream checkout. The prompt generator in `data_generator/` also needs
`.[local]` for generation. Smoke checks invoke real models. `--skip-api` filters
hosted editors only. For a CPU-only tool check, run

```bash
python scripts/smoke_components.py --config api --only exec_editor --only-editors cv2 --skip-api --input photo.png
```

| Script | Purpose |
|---|---|
| `smoke_components.py` | load and run each enabled local model one by one (GPU memory / weight check) |
| `icedit_local_api_server.py` | optional local HTTP server for the ICEdit editor |
| `merge_config.py` | write a merged YAML (base + overlay) for inspection |

The supported user interfaces are the `photoagent` CLI, the Python package, `photoagent-server`,
`photoagent-mcp` and `photoagent-demo` (see the main README).
