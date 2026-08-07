"""Qwen-Image-Edit-2511 (Rapid-AIO) on Modal, with a phone-friendly Gradio UI.

Deploy:
    modal deploy modal_app.py

The web UI runs on a cheap CPU container; the model runs in a separate
H100 container that spins up on demand and scales to zero when idle.
The first request ever downloads ~60 GB of weights into a Modal Volume,
so it takes several minutes; afterwards cold starts are much faster and
warm requests take a few seconds (4 steps, cfg 1.0).
"""

import io
import random

import modal

APP_NAME = "qwen-image-edit"
CACHE_DIR = "/cache"
MINUTES = 60
MAX_SEED = 2**31 - 1

BASE_MODEL = "Qwen/Qwen-Image-Edit-2511"
RAPID_TRANSFORMER = "prithivMLmods/Qwen-Image-Edit-Rapid-AIO-V19"

NEGATIVE_PROMPT = (
    "worst quality, low quality, bad anatomy, bad hands, text, error, missing fingers, "
    "extra digit, fewer digits, cropped, jpeg artifacts, signature, watermark, username, blurry"
)

# Optional style LoRAs (hidden behind the "Advanced" accordion in the UI).
ADAPTER_SPECS = {
    "Photo-to-Anime": {
        "repo": "autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime",
        "weights": "Qwen-Image-Edit-2509-Photo-to-Anime_000001000.safetensors",
        "adapter_name": "photo-to-anime",
    },
    "Multiple-Angles": {
        "repo": "dx8152/Qwen-Edit-2509-Multiple-angles",
        "weights": "镜头转换.safetensors",
        "adapter_name": "multiple-angles",
    },
    "Upscaler": {
        "repo": "starsfriday/Qwen-Image-Edit-2511-Upscale2K",
        "weights": "qwen_image_edit_2511_upscale.safetensors",
        "adapter_name": "upscale-2k",
    },
    "Unblur-Anything": {
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Unblur-Upscale",
        "weights": "Qwen-Image-Edit-Unblur-Upscale_15.safetensors",
        "adapter_name": "unblur-anything",
    },
    "Anything2Real": {
        "repo": "lrzjason/Anything2Real_2601",
        "weights": "anything2real_2601.safetensors",
        "adapter_name": "anything2real",
    },
    "Hyper-Realistic-Portrait": {
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait",
        "weights": "HRP_20.safetensors",
        "adapter_name": "hyper-realistic-portrait",
    },
    "Pixar-Inspired-3D": {
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Pixar-Inspired-3D",
        "weights": "PI3_20.safetensors",
        "adapter_name": "pi3",
    },
    "Polaroid-Photo": {
        "repo": "prithivMLmods/Qwen-Image-Edit-2511-Polaroid-Photo",
        "weights": "Qwen-Image-Edit-2511-Polaroid-Photo.safetensors",
        "adapter_name": "polaroid-photo",
    },
}

app = modal.App(APP_NAME)

cache_vol = modal.Volume.from_name("qwen-image-edit-hf-cache", create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==5.14.1",
        "accelerate==1.14.0",
        "diffusers==0.39.0",
        "peft==0.19.1",
        "huggingface-hub==1.24.0",
        "kernels==0.16.0",
        "pillow",
        "numpy",
    )
    .env({"HF_HOME": f"{CACHE_DIR}/huggingface"})
    .add_local_python_source("qwenimage")
)

web_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "gradio==5.49.1",
    "fastapi[standard]",
    "pillow",
)


@app.cls(
    image=gpu_image,
    gpu="H100",
    volumes={CACHE_DIR: cache_vol},
    timeout=20 * MINUTES,
    scaledown_window=5 * MINUTES,
    max_containers=1,
)
class QwenImageEdit:
    @modal.enter()
    def load(self):
        import torch

        from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
        from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel

        dtype = torch.bfloat16
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            BASE_MODEL,
            transformer=QwenImageTransformer2DModel.from_pretrained(
                RAPID_TRANSFORMER,
                torch_dtype=dtype,
                device_map="cuda",
            ),
            torch_dtype=dtype,
        ).to("cuda")

        try:
            from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

            self.pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())
            print("Flash Attention 3 processor set.")
        except Exception as e:
            print(f"FA3 unavailable, using default attention: {e}")

        self.loaded_adapters: set = set()
        self.lora_active = False
        cache_vol.commit()

    def _set_lora(self, lora: str | None):
        if not lora:
            if self.lora_active:
                self.pipe.disable_lora()
                self.lora_active = False
            return
        spec = ADAPTER_SPECS[lora]
        name = spec["adapter_name"]
        if name not in self.loaded_adapters:
            print(f"Loading LoRA {lora} from {spec['repo']}")
            self.pipe.load_lora_weights(
                spec["repo"], weight_name=spec["weights"], adapter_name=name
            )
            self.loaded_adapters.add(name)
            cache_vol.commit()
        self.pipe.set_adapters([name], adapter_weights=[1.0])
        self.pipe.enable_lora()
        self.lora_active = True

    @modal.method()
    def edit(
        self,
        image_bytes: bytes,
        prompt: str,
        lora: str | None = None,
        steps: int = 4,
        guidance: float = 1.0,
        seed: int = -1,
    ) -> tuple[bytes, int]:
        import gc

        import torch
        from PIL import Image

        gc.collect()
        torch.cuda.empty_cache()

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Fit the output to the input aspect ratio, long side 1024, multiple of 8.
        w, h = image.size
        if w > h:
            nw, nh = 1024, int(1024 * h / w)
        else:
            nh, nw = 1024, int(1024 * w / h)
        width, height = (nw // 8) * 8, (nh // 8) * 8

        self._set_lora(lora)

        if seed < 0:
            seed = random.randint(0, MAX_SEED)
        generator = torch.Generator(device="cuda").manual_seed(seed)

        try:
            result = self.pipe(
                image=[image],
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                height=height,
                width=width,
                num_inference_steps=int(steps),
                generator=generator,
                true_cfg_scale=float(guidance),
            ).images[0]
        finally:
            gc.collect()
            torch.cuda.empty_cache()

        buf = io.BytesIO()
        result.save(buf, format="PNG")
        return buf.getvalue(), seed


@app.function(
    image=web_image,
    scaledown_window=15 * MINUTES,
    max_containers=1,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def ui():
    import gradio as gr
    from fastapi import FastAPI
    from PIL import Image

    model = QwenImageEdit()

    def run_edit(image, prompt, lora, steps, guidance, seed, progress=gr.Progress()):
        if image is None:
            raise gr.Error("Please add an image first.")
        if not prompt or not prompt.strip():
            raise gr.Error("Please describe the edit.")
        progress(0.05, desc="Sending to GPU (cold start can take a few minutes)…")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        out_bytes, used_seed = model.edit.remote(
            buf.getvalue(),
            prompt.strip(),
            None if lora in (None, "None") else lora,
            int(steps),
            float(guidance),
            int(seed),
        )
        return Image.open(io.BytesIO(out_bytes)), used_seed

    css = """
    .gradio-container {max-width: 540px !important; margin: 0 auto !important; padding: 8px !important;}
    footer {display: none !important;}
    #edit-btn {width: 100%;}
    """

    with gr.Blocks(title="Qwen Image Edit", css=css, theme=gr.themes.Soft()) as demo:
        gr.Markdown("### 🎨 Qwen Image Edit\nUpload a photo, say what to change.")
        input_image = gr.Image(type="pil", label="Image", height=300)
        prompt = gr.Textbox(
            label="Edit prompt",
            placeholder="e.g. Transform into anime",
            lines=2,
        )
        edit_btn = gr.Button("✨ Edit image", variant="primary", elem_id="edit-btn")
        output_image = gr.Image(label="Result", height=340, format="png")
        with gr.Accordion("Advanced", open=False):
            lora = gr.Dropdown(
                choices=["None"] + list(ADAPTER_SPECS.keys()),
                value="None",
                label="Style LoRA",
            )
            steps = gr.Slider(1, 20, value=4, step=1, label="Steps")
            guidance = gr.Slider(1.0, 10.0, value=1.0, step=0.1, label="Guidance scale")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            used_seed = gr.Number(label="Seed used", interactive=False)

        edit_btn.click(
            run_edit,
            inputs=[input_image, prompt, lora, steps, guidance, seed],
            outputs=[output_image, used_seed],
            concurrency_limit=4,
        )

    demo.queue(max_size=16)
    return gr.mount_gradio_app(app=FastAPI(), blocks=demo, path="/")
