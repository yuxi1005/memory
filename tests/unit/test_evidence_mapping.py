from src.adapters.locomo_adapter import load_locomo_sample
from src.eval.evidence_mapping import evidence_turn_ids_to_memory_ids
from src.memory.writer import build_memory_units


def test_evidence_turn_ids_can_map_to_turn_memories(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    gold_memory_ids = evidence_turn_ids_to_memory_ids(
        sample=sample,
        memories=memories,
        evidence_turn_ids=["D1:1"],
    )

    assert len(gold_memory_ids) == 1
    assert gold_memory_ids[0] == "s1__turn_D1_1"


def test_unknown_evidence_turn_id_returns_empty_list(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    gold_memory_ids = evidence_turn_ids_to_memory_ids(
        sample=sample,
        memories=memories,
        evidence_turn_ids=["D999:999"],
    )

    assert gold_memory_ids == []