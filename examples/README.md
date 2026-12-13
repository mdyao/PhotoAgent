# Examples

| File | What it shows |
|---|---|
| `01_one_liner.py` | edit one photo from Python |
| `02_batch_with_gears.py` | edit a folder at two strengths and compare scores |
| `configs/claude_fal.yaml` | custom config: Claude perceiver + fal.ai Qwen-Image-Edit |
| `configs/local_ollama.yaml` | no API key at all: local Ollama VLM + OpenCV/PIL tools |
| `configs/openai_gateway.yaml` | everything through one OpenAI-compatible gateway (OneAPI / NewAPI / company proxy) |
| `configs/pika_nano_banana.yaml` | Pika editor plus a separate VLM key |
| `configs/libtv_and_custom_relay.yaml` | LibTV and a list of custom image models |
| `inputs/` | two clean synthetic, metadata-free PNG sample photos (`input1.png`, `input2.png`) provided for testing |

Install the API core with `pip install -e .` from the repository root. Run the Python
examples from there. The YAML files inherit the API preset and specify their own
providers. The Ollama example requires a running local server with `qwen2.5vl:7b`.
For environment detection, run `photoagent doctor`.
