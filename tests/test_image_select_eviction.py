import pytest

from fatih_hoca.image_select import select_image
from fatih_hoca.types import Pick, SelectionFailure


def _snap(*, llm_in_flight=0, llm_loaded=False, llm_queue=0,
          image_resident=False, vram_mb=None, mode="full",
          fullscreen=False, ext_gpu=0.0, gpu_util=0, other_queue=0):
    # llm_queue = ready tasks needing the LLM; other_queue = ready image /
    # mechanical tasks (counted in total_ready_count, never in llm_ready_count).
    # Realistic 8GB-GPU story (measured 2026-12-15): non-resident idle GPU
    # has ~5600MB free; with the image server RESIDENT after a render, raw
    # free VRAM is only ~1250MB. The
    # old default (6000 free WITH the server resident) was physically
    # impossible on the 8GB card and masked the missing residency credit
    # in the VRAM-fit gate (warm image #2..N always skipped local).
    if vram_mb is None:
        vram_mb = 1250 if image_resident else 6000
    class _Local:
        model_name = "qwen2.5" if llm_loaded else None
        requests_processing = llm_in_flight
    class _QP:
        total_ready_count = llm_queue + other_queue
        llm_ready_count = llm_queue
    class _S:
        local = _Local()
        queue_profile = _QP()
        in_flight_calls = []
        image_server_resident = image_resident
        image_server_vram_mb = 3900 if image_resident else 0
        vram_available_mb = vram_mb
        load_mode = mode
        foreground_fullscreen = fullscreen
        external_gpu_fraction = ext_gpu
        gpu_utilization_pct = gpu_util
    return _S()


@pytest.fixture
def real_exe(tmp_path, monkeypatch):
    """A real, existing file path for CLAIR_OBSCUR_EXE. Selection eligibility
    now requires the exe to exist on disk (design §10: filter absent backend
    at selection time), so tests that expect local ELIGIBLE must point at a
    file that actually exists."""
    p = tmp_path / "clair_obscur_server.exe"
    p.write_text("#!/bin/sh\n")
    monkeypatch.setenv("CLAIR_OBSCUR_EXE", str(p))
    return str(p)


def test_huge_when_llm_in_flight(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(llm_in_flight=1))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_high_when_llm_loaded(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(llm_loaded=True))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


# ── GPU-free preference (user policy 2026-12-11) ─────────────────────────
# llama-server off + nothing in flight or queued for the LLM + GPU not busy +
# no fullscreen app → local is preferred over EVERY cloud provider, as a rule
# (not a score nudge), as long as it passes eligibility (incl. VRAM fit).


def test_free_gpu_prefers_local_over_every_cloud(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot", lambda: _snap())
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_free_gpu_preference_is_a_rule_not_a_score(monkeypatch, real_exe):
    """Re-ranking cloud quality must not silently undo the policy."""
    import dataclasses
    from fatih_hoca import image_providers
    boosted = [dataclasses.replace(m, quality_rank=9.9) if not m.is_local else m
               for m in image_providers.image_catalog()]
    monkeypatch.setattr("fatih_hoca.image_select.image_catalog", lambda: boosted)
    monkeypatch.setattr("fatih_hoca.image_select._snapshot", lambda: _snap())
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_busy_gpu_keeps_cold_start_cost_cloud_wins(monkeypatch, real_exe):
    """Another app keeps the GPU busy (game/render; on Windows the only
    visible signal is utilization) → 8.0 (HF) > 8.5 − 2.0 = 6.5 (local)."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(gpu_util=60))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.name == "huggingface/flux-schnell"


def test_light_gpu_load_still_counts_as_free(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(gpu_util=10))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_fullscreen_blocks_preference_even_in_full_mode(monkeypatch, real_exe):
    """Full mode keeps local ELIGIBLE (no veto) but a fullscreen app means
    the GPU is not idle, so it is not PREFERRED."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(fullscreen=True, mode="full"))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_external_vram_blocks_preference_even_in_full_mode(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(ext_gpu=0.4, mode="full"))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_queued_llm_work_blocks_preference(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(llm_queue=2))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_ready_image_and_mechanical_tasks_do_not_block_preference(monkeypatch, real_exe):
    """The image task being admitted is itself ready; counting it as queued
    LLM work made cold local unpickable in production."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(other_queue=3))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_free_gpu_without_vram_room_stays_cloud(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(vram_mb=2000))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_resident_with_warm_bonus_picks_local(monkeypatch, real_exe):
    """Image-server warm → local score = 8.5 + 1.0 = 9.5 > HF 8.0."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_residency_credit_makes_warm_local_eligible(monkeypatch, real_exe):
    """Warm-batch image #2..N on the 8GB GPU: raw free VRAM (1250) is BELOW
    the model's 2500MB need because the resident server itself holds ~4GB.
    The VRAM-fit gate must credit the resident server's own footprint
    (reuse-by-warm needs no NEW VRAM) — then local is eligible and wins via
    the warm bonus (8.5 + 1.0 = 9.5 > HF 8.0)."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, vram_mb=1250))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.provider == "clair_obscur"


def test_no_residency_credit_when_not_resident(monkeypatch, real_exe):
    """Cold server + genuinely low free VRAM: no credit applies, local stays
    gated. Every cloud provider has failed, so an eligible local would win
    over the demoted (failed) clouds — a re-picked failed cloud proves the
    gate (not scoring) filtered local."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(vram_mb=1250))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality",
                        failures=["huggingface/flux-schnell",
                                  "pollinations/flux"],
                        hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_warm_server_after_a_render_stays_local(monkeypatch, real_exe):
    """Live 2026-12-15 (#2017534): two minutes after a local render the
    server was still resident; the sidecar read 1250MB free and local was
    FILTERED (1250 + 3900 credit < the old 5300 'need', which was
    ComfyUI's allocator peak), so the image went to Pollinations. Against
    the measured need it is eligible, and warm local wins."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, vram_mb=1250,
                                      mode="balanced"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    pick = select_image(quality_tier="quality", failures=[], hf_available=False)
    assert pick.model.provider == "clair_obscur"


def test_cold_start_with_a_busier_desktop_stays_local(monkeypatch, real_exe):
    """The desktop's VRAM share moves by hundreds of MB (2.2-2.9GB seen on
    the 8GB card); 3000MB free renders at ~11s vs ~9s, so it must not
    flip a free GPU to cloud."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(vram_mb=3000))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    pick = select_image(quality_tier="quality", failures=[], hf_available=False)
    assert pick.model.provider == "clair_obscur"


def test_vram_too_low_filters_local(monkeypatch, real_exe):
    # Exe EXISTS (real_exe) so provider-availability passes; local must still
    # be filtered on the VRAM-fit gate alone.
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(vram_mb=2000))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_minimal_load_mode_vetoes_local(monkeypatch, real_exe):
    """Minimal = cloud-only (mirrors selector's load_mode_minimal veto).

    Warm-resident local would normally win (8.5 > 8.0), but under Minimal a
    local image pick would shut down the loaded llama and grab ~4.5GB VRAM —
    so local must be skipped even with plenty of VRAM. load_mode rides the
    merged snapshot (no client wired here → singleton-only fallback; the
    client-path split is covered by
    test_minimal_veto_reads_client_seam_not_singleton)."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="minimal"))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_minimal_load_mode_never_falls_back_to_local(monkeypatch, real_exe):
    """If every cloud provider has failed, Minimal re-picks a (demoted)
    failed cloud rather than falling back to a local image model."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="minimal"))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality",
                        failures=["huggingface/flux-schnell",
                                  "pollinations/flux"],
                        hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_full_load_mode_keeps_local_pickable(monkeypatch, real_exe):
    """Explicit load_mode='full' leaves local eligible (warm-resident
    local wins as before)."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="full"))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_minimal_veto_reads_client_seam_not_singleton(monkeypatch, real_exe):
    """Process-split regression (sidecar): in prod ``/mode minimal`` lands on
    the SIDECAR NerdHerd via NerdHerdClient — the orchestrator-process
    singleton's LoadManager stays "full" forever. The veto must see the
    client-backed load_mode through the merged view (_effective_snapshot's
    CLIENT base), NOT the singleton seam.

    Here the singleton seam (``_snapshot``) explicitly says load_mode="full"
    with warm-resident local (which would win), while the client cache —
    reached through the REAL ``nerd_herd.snapshot()`` → ``get_default()`` →
    ``client.snapshot()`` round-trip — says "minimal". Only the outermost
    client fetch is faked (the cached snapshot, normally refreshed over HTTP);
    the veto comparison itself is NOT mocked. If the veto still read the
    singleton, local would be picked and this test would fail."""
    from nerd_herd import client as nh_client
    from nerd_herd.types import SystemSnapshot

    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="full"))
    monkeypatch.setenv("HF_TOKEN", "x")

    c = nh_client.NerdHerdClient()
    # Client base needs realistic VRAM too (it is the merged view's base):
    # the test must prove the MINIMAL VETO excludes local, not the VRAM gate.
    c._cached_snapshot = SystemSnapshot(load_mode="minimal",
                                        vram_available_mb=6000)
    monkeypatch.setattr(nh_client, "_default", c)

    # Sanity: the two surfaces genuinely disagree (the process split).
    import fatih_hoca.image_select as image_select_mod
    assert image_select_mod._snapshot().load_mode == "full"
    import nerd_herd
    assert nerd_herd.snapshot().load_mode == "minimal"

    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


# ── FIX 3.3: S13/S14 desktop-veto parity in the image path ─────────────
# select(needs_image=True) bypasses ALL selector eligibility, so the image
# path must mirror the hard-veto semantics under M4: load_mode "full"
# SILENCES desktop signals; heavy/shared honor them; minimal is already a
# blanket local veto. Eligibility-only — cloud is never affected. Warm-
# resident fixtures would otherwise WIN (8.5 > 8.0), so a cloud pick proves
# the veto (not scoring) excluded local.


def test_fullscreen_shared_vetoes_local(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="balanced",
                                      fullscreen=True))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_fullscreen_full_mode_keeps_local(monkeypatch, real_exe):
    """M4 'full' silences desktop signals — fullscreen must NOT veto."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="full",
                                      fullscreen=True))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_external_gpu_heavy_vetoes_local(monkeypatch, real_exe):
    """S14 hard threshold: another process owns >=30% VRAM → veto local."""
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="balanced",
                                      ext_gpu=0.4))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.is_local is False


def test_external_gpu_full_mode_keeps_local(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="full",
                                      ext_gpu=0.4))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_external_gpu_below_threshold_keeps_local(monkeypatch, real_exe):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(image_resident=True, mode="balanced",
                                      ext_gpu=0.2))
    monkeypatch.setenv("HF_TOKEN", "x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_local_unavailable_filters_local(monkeypatch):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot",
                        lambda: _snap(vram_mb=8000))
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.delenv("CLAIR_OBSCUR_EXE", raising=False)
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


# ── Weights-present gate ──────────────────────────────────────────────────
# A local entry whose weights are not in the ComfyUI checkout would win on a
# free GPU, cold-start the server, then fail ComfyUI's prompt validation —
# on every /image. Filter it at selection, like the exe check.

_ALL_CLOUD_FAILED = ["huggingface/flux-schnell", "pollinations/flux"]


def _local_entry():
    from fatih_hoca.image_providers import image_catalog
    return next(m for m in image_catalog() if m.is_local)


def _put_weights(root, *, unet_dir="diffusion_models", te_dir="text_encoders"):
    m = _local_entry()
    for sub, name in ((unet_dir, m.unet), (te_dir, m.text_encoder),
                      ("vae", m.vae)):
        d = root / "models" / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("w")


def _free_gpu(monkeypatch):
    monkeypatch.setattr("fatih_hoca.image_select._snapshot", lambda: _snap())
    monkeypatch.setenv("HF_TOKEN", "x")


def test_missing_weights_filter_local(monkeypatch, real_exe, tmp_path):
    """Every cloud failed, so an ELIGIBLE local would be picked: a re-picked
    failed cloud proves the gate filtered local."""
    _free_gpu(monkeypatch)
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    pick = select_image(quality_tier="quality", failures=_ALL_CLOUD_FAILED,
                        hf_available=True)
    assert pick.model.is_local is False


def test_one_missing_part_filters_local(monkeypatch, real_exe, tmp_path):
    _free_gpu(monkeypatch)
    _put_weights(tmp_path)
    (tmp_path / "models" / "vae" / _local_entry().vae).unlink()
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.is_local is False


def test_present_weights_keep_local(monkeypatch, real_exe, tmp_path):
    _free_gpu(monkeypatch)
    _put_weights(tmp_path)
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_legacy_comfy_folder_names_count(monkeypatch, real_exe, tmp_path):
    """ComfyUI also loads diffusion weights from models/unet and text
    encoders from models/clip."""
    _free_gpu(monkeypatch)
    _put_weights(tmp_path, unet_dir="unet", te_dir="clip")
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert pick.model.provider == "clair_obscur"


def test_unverifiable_layouts_pass_weights_gate(monkeypatch, real_exe, tmp_path):
    """No checkout dir, the a1111 backend (serves its own checkpoint) and an
    extra_model_paths.yaml (weights can live anywhere) cannot be verified."""
    from fatih_hoca.image_select import _weights_present
    m = _local_entry()
    monkeypatch.delenv("CLAIR_OBSCUR_DIR", raising=False)
    assert _weights_present(m) is True
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    assert _weights_present(m) is False
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "a1111")
    assert _weights_present(m) is True
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    (tmp_path / "extra_model_paths.yaml").write_text("x")
    assert _weights_present(m) is True


def test_checkpoint_gate_follows_operator_override(monkeypatch, tmp_path):
    """paintress renders CLAIR_OBSCUR_MODEL in place of the catalog
    checkpoint, so that is the file the gate must find."""
    from fatih_hoca.image_select import _weights_present
    from fatih_hoca.registry import ImageModelInfo
    m = ImageModelInfo(name="clair_obscur/sd", provider="clair_obscur",
                       location="local", checkpoint="catalog.safetensors")
    d = tmp_path / "models" / "checkpoints"
    d.mkdir(parents=True)
    (d / "operator.safetensors").write_text("w")
    monkeypatch.setenv("CLAIR_OBSCUR_DIR", str(tmp_path))
    assert _weights_present(m) is False
    monkeypatch.setenv("CLAIR_OBSCUR_MODEL", "operator.safetensors")
    assert _weights_present(m) is True
