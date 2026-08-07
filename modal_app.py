"""Qwen-Image-Edit-2511 (Rapid-AIO) on Modal, with a phone-friendly web UI.

Deploy:
    modal deploy modal_app.py

The web UI (web/index.html, styled after the Qwen-Image-Edit-2509-LoRAs-Fast
Space) runs on a cheap CPU container; the model runs in a separate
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

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]")
    .add_local_file("web/index.html", "/assets/index.html")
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
    """Serve the phone-friendly frontend + a spawn/poll API.

    Inference is submitted with .spawn() and polled by the browser, so a slow
    GPU cold start never hits Modal's idle-HTTP timeout on a single request.
    """
    import base64

    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse
    from pydantic import BaseModel

    web_app = FastAPI(title="Qwen Image Edit")
    model = QwenImageEdit()

    lora_options = '<option value="None">None (base editing)</option>' + "".join(
        f'<option value="{name}">{name}</option>' for name in ADAPTER_SPECS
    )
    with open("/assets/index.html", encoding="utf-8") as f:
        index_html = f.read().replace("__LORA_OPTIONS__", lora_options)

    class EditRequest(BaseModel):
        image: str  # data URL or plain base64
        prompt: str
        lora: str = "None"
        steps: int = 4
        guidance: float = 1.0
        seed: int = -1  # -1 = random

    @web_app.get("/", response_class=HTMLResponse)
    async def index():
        return index_html

    @web_app.post("/api/edit")
    async def api_edit(req: EditRequest):
        if not req.prompt.strip():
            raise HTTPException(422, "Prompt is empty.")
        data = req.image.split(",", 1)[-1]
        try:
            image_bytes = base64.b64decode(data)
        except Exception:
            raise HTTPException(422, "Could not decode image.")
        if not image_bytes:
            raise HTTPException(422, "Image is empty.")
        lora = None if req.lora in ("", "None") else req.lora
        if lora is not None and lora not in ADAPTER_SPECS:
            raise HTTPException(422, f"Unknown LoRA: {lora}")
        call = await model.edit.spawn.aio(
            image_bytes,
            req.prompt.strip(),
            lora,
            max(1, min(50, req.steps)),
            max(1.0, min(10.0, req.guidance)),
            req.seed,
        )
        return {"call_id": call.object_id}

    @web_app.get("/api/result/{call_id}")
    async def api_result(call_id: str):
        try:
            call = modal.FunctionCall.from_id(call_id)
        except Exception:
            raise HTTPException(404, "Unknown job.")
        try:
            png_bytes, seed = await call.get.aio(timeout=0)
        except TimeoutError:
            return JSONResponse({"status": "pending"}, status_code=202)
        except Exception as e:
            raise HTTPException(500, f"Edit failed: {e}")
        b64 = base64.b64encode(png_bytes).decode()
        return {"image": f"data:image/png;base64,{b64}", "seed": seed}

    return web_app
