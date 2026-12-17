"""Static image-provider catalog. Image providers are NOT in cloud /models
discovery (LLM-only), so they're registered here: the cloud providers plus
the local clair_obscur (ComfyUI) model.
"""
from __future__ import annotations

from .registry import ImageModelInfo


def image_catalog() -> list[ImageModelInfo]:
    return [
        ImageModelInfo(
            name="pollinations/flux", provider="pollinations", location="cloud",
            endpoint="https://image.pollinations.ai/prompt/",
            quality_rank=6.0, cost_per_image=0.0, vram_mb=0,
            supports_seed=True, tier="free",
        ),
        ImageModelInfo(
            name="huggingface/flux-schnell", provider="huggingface", location="cloud",
            endpoint="https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
            quality_rank=8.0, cost_per_image=0.0, vram_mb=0,
            supports_seed=True, tier="free",
        ),
        ImageModelInfo(
            name="clair_obscur/flux3-klein", provider="clair_obscur",
            location="local", endpoint="",  # set at dispatch from base_url()
            # FLUX.3 image klein (BFL, 5.6B, Qwen3-VL text encoder): counts,
            # multi-subject layouts and in-image text that CLIP-era SDXL
            # could not follow.
            quality_rank=8.5, cost_per_image=0.0,
            # Free VRAM it needs to render at near-full speed. ComfyUI's
            # dynamic loading fills whatever is free (it peaked at ~5.3 GB on
            # an idle card), so that peak is NOT the requirement. Measured on
            # an RTX 3070 Ti 8 GB (2026-12-15, int8, 1024², warm), another
            # process holding the rest: 5.8 GB free → 9.2 s, 4.4 → 10.1,
            # 3.5 → 10.8, 2.5 → 11.3, 1.5 → 18-19 s. The cliff is below 2.5.
            vram_mb=2500,
            supports_seed=True, tier="local",
            # The step-distilled release: 16 steps, no CFG (the template's
            # regime). The undistilled -base file needs cfg 3.5 / 50 steps
            # (~49 s/image on the same card) and is a fine-tuning base.
            unet="flux3-image-klein-int8-convrot.safetensors",
            text_encoder="qwen3vl_4b_int8_convrot.safetensors",
            text_encoder_type="flux3",
            vae="flux2-vae.safetensors",
            latent="EmptyFlux2LatentImage",
            native_px=1024, steps=16, cfg=1.0,
            sampler="euler", scheduler="simple",
        ),
    ]
