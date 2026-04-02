from pathlib import Path

from src.adapters.locomo_adapter import load_locomo_sample
from src.eval.evidence_mapping import evidence_turn_ids_to_memory_ids
from src.eval.retrieval_metrics import evaluate_retrieval_case
from src.memory.event_builder import build_events
from src.memory.writer import build_memory_units
from src.retrieval.two_stage import two_stage_retrieve


def test_locomo10_minimal_eval():
    path = Path("data/raw/locomo/locomo10.json")
    sample = load_locomo_sample(path, index=0)

    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    assert len(sample.sessions) > 0
    assert len(memories) > 0
    assert len(events) > 0
    assert len(sample.qa) > 0

    qa_item = sample.qa[0]
    result = two_stage_retrieve(
        query=qa_item.question,
        events=events,
        memories=memories,
        top_events=2,
        top_memories=5,
    )

    assert len(result.ranked_memories) > 0

    predicted_ids = [m.memory_id for m in result.ranked_memories]
    gold_memory_ids = evidence_turn_ids_to_memory_ids(
        sample=sample,
        memories=memories,
        evidence_turn_ids=qa_item.evidence_turn_ids,
    )

    assert len(gold_memory_ids) > 0

    metrics = evaluate_retrieval_case(
        query=qa_item.question,
        predicted_turn_ids=predicted_ids,
        gold_turn_ids=gold_memory_ids,
        k=5,
    )

    assert "hit@5" in metrics
    assert "recall@5" in metrics
    assert "mrr" in metrics