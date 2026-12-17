from fatih_hoca.image_select import select_image
from fatih_hoca.types import Pick, SelectionFailure


def test_picks_highest_quality_available(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.name == "huggingface/flux-schnell"


def test_falls_back_to_pollinations_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    pick = select_image(quality_tier="fast", failures=[], hf_available=False)
    assert pick.model.name == "pollinations/flux"


def test_failed_sole_provider_is_retried_not_starved(monkeypatch):
    """failed_models means "prefer another provider", not "never again".

    Live 2026-12-11 (/image task #1965710): one transient Pollinations 503
    put pollinations/flux in failed_models; with HF and local unavailable
    the pool came up empty on every admission tick. Beckman treats an
    empty pool as transient availability and never advances
    worker_attempts on it, so the task looped every ~4s forever. Re-picking
    the failed provider lets the real retry ladder (backoff + attempt cap)
    bound it instead."""
    monkeypatch.delenv("CLAIR_OBSCUR_EXE", raising=False)
    pick = select_image(quality_tier="fast",
                        failures=["pollinations/flux"], hf_available=False)
    assert isinstance(pick, Pick)
    assert pick.model.name == "pollinations/flux"


def test_unfailed_provider_beats_higher_quality_failed_one(monkeypatch):
    monkeypatch.delenv("CLAIR_OBSCUR_EXE", raising=False)
    pick = select_image(quality_tier="quality",
                        failures=["huggingface/flux-schnell"], hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.name == "pollinations/flux"


def test_all_eligible_failed_retries_best_scoring(monkeypatch):
    monkeypatch.delenv("CLAIR_OBSCUR_EXE", raising=False)
    pick = select_image(quality_tier="quality",
                        failures=["pollinations/flux", "huggingface/flux-schnell"],
                        hf_available=True)
    assert isinstance(pick, Pick)
    assert pick.model.name == "huggingface/flux-schnell"


def test_no_eligible_provider_at_all_is_still_availability_failure(monkeypatch):
    """Failures never CREATE eligibility: a pool empty for real reasons
    (budget/env/VRAM) still surfaces as a SelectionFailure."""
    monkeypatch.delenv("CLAIR_OBSCUR_EXE", raising=False)
    pick = select_image(quality_tier="fast",
                        failures=["pollinations/flux"], hf_available=False,
                        remaining_budget_usd=-1.0)
    assert isinstance(pick, SelectionFailure)
    assert pick.reason == "availability"


def test_failed_pollinations_falls_to_hf():
    pick = select_image(quality_tier="fast",
                        failures=["pollinations/flux"], hf_available=True)
    assert pick.model.name == "huggingface/flux-schnell"


def test_failures_with_unknown_names_does_not_crash():
    pick = select_image(quality_tier="fast",
                        failures=["something/unrelated"], hf_available=True)
    assert pick.model.name == "huggingface/flux-schnell"


def test_pick_carries_top_summary():
    pick = select_image(quality_tier="quality", failures=[], hf_available=True)
    assert isinstance(pick, Pick)
    assert "huggingface/flux-schnell" in pick.top_summary
