from fatih_hoca.image_providers import image_catalog
from fatih_hoca.registry import ImageModelInfo

_LOCAL = "clair_obscur/flux3-klein"


def test_catalog_has_clair_obscur_entry():
    cat = {m.name: m for m in image_catalog()}
    assert _LOCAL in cat
    co = cat[_LOCAL]
    assert isinstance(co, ImageModelInfo)
    assert co.provider == "clair_obscur"
    assert co.is_local is True
    # Free VRAM for near-full-speed rendering, NOT ComfyUI's allocator
    # peak (it fills whatever is free); fits 8GB with the desktop's share.
    assert 1500 < co.vram_mb <= 4000
    assert co.cost_per_image == 0.0


def test_cloud_entries_still_present():
    """Plan 2 must NOT remove or reorder Plan 1 v2's cloud entries."""
    names = {m.name for m in image_catalog()}
    assert "pollinations/flux" in names
    assert "huggingface/flux-schnell" in names


def test_local_flux3_klein_entry_carries_its_files_and_sampling_profile():
    """FLUX.3 image klein ships as split files (diffusion weights, Qwen3-VL
    text encoder, FLUX.2 VAE), each with its own ComfyUI loader, and the
    step-distilled release samples at 16 steps without CFG (ComfyUI's
    template regime; verified on a real ComfyUI 2026-12-15)."""
    m = next(m for m in image_catalog() if m.name == _LOCAL)
    assert m.checkpoint == ""
    assert m.unet == "flux3-image-klein-int8-convrot.safetensors"
    assert m.text_encoder == "qwen3vl_4b_int8_convrot.safetensors"
    assert m.text_encoder_type == "flux3"
    assert m.vae == "flux2-vae.safetensors"
    assert m.latent == "EmptyFlux2LatentImage"
    assert m.native_px == 1024
    assert (m.steps, m.cfg, m.sampler, m.scheduler) == \
        (16, 1.0, "euler", "simple")


def test_local_outranks_free_cloud_on_quality():
    cat = {m.name: m for m in image_catalog()}
    assert cat[_LOCAL].quality_rank > cat["pollinations/flux"].quality_rank


def test_cloud_entries_carry_no_local_profile():
    for m in image_catalog():
        if not m.is_local:
            assert m.checkpoint == "" and m.unet == "" and m.native_px == 0
            assert m.steps == 0
