from pathlib import Path

from src.adapters.locomo_adapter import load_locomo_sample


def test_locomo10_real_file_exists():
    path = Path("data/raw/locomo/locomo10.json")
    assert path.exists()


def test_locomo10_can_be_loaded():
    path = Path("data/raw/locomo/locomo10.json")
    sample = load_locomo_sample(path, index=0)

    assert sample.sample_id
    assert len(sample.sessions) > 0
    assert len(sample.qa) > 0


def test_locomo10_sessions_have_turns():
    path = Path("data/raw/locomo/locomo10.json")
    sample = load_locomo_sample(path, index=0)

    total_turns = sum(len(s.turns) for s in sample.sessions)
    assert total_turns > 0