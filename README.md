# Qwen-Image-Edit-2511-LoRAs-Fast

Image editing with [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
using the fast [Rapid-AIO](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V19)
merged checkpoint (4 steps, cfg 1.0), plus optional style LoRAs.

Source imported from the Hugging Face Space
[prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast](https://huggingface.co/spaces/prithivMLmods/Qwen-Image-Edit-2511-LoRAs-Fast).

## Hosting on Modal

`modal_app.py` hosts the model on [Modal](https://modal.com) with a simple,
phone-friendly web UI (`web/index.html`, styled after the
[Qwen-Image-Edit-2509-LoRAs-Fast](https://huggingface.co/spaces/prithivMLmods/Qwen-Image-Edit-2509-LoRAs-Fast)
Space): image + prompt + quick-prompt chips, with LoRA/steps/seed under
Advanced Settings.

```bash
pip install modal
modal token set --token-id <id> --token-secret <secret>
modal deploy modal_app.py
```

The deploy prints a permanent `*.modal.run` URL for the UI.

How it works:

- The UI runs on a cheap CPU container.
- Inference runs in an on-demand **H100** container that scales to zero when
  idle (5 min keep-warm), so you only pay while editing.
- Model weights (~60 GB) are cached in a Modal Volume. The very first request
  downloads them and takes several minutes; later cold starts are much faster,
  and warm edits take a few seconds.

## Original Hugging Face Space files

- `app.py` + `index.html` — the original ZeroGPU Space (Gradio Server mode)
- `qwenimage/` — vendored pipeline, transformer, and FA3 attention processor
- `examples/` — example images used by the Space UI
