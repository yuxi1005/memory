from src.adapters.locomo_adapter import load_locomo_sample
from src.eval.retrieval_metrics import evaluate_retrieval_case
from src.memory.event_builder import build_events
from src.memory.writer import build_memory_units
from src.retrieval.two_stage import two_stage_retrieve


def test_week1_minimal_flow(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    qa_item = sample.qa[0]

    result = two_stage_retrieve(
        query=qa_item.question,
        events=events,
        memories=memories,
        top_events=2,
        top_memories=3,
    )

    predicted_memory_ids = [item.memory_id for item in result.ranked_memories]

    assert len(events) == 2
    assert len(memories) >= sum(len(s.turns) for s in sample.sessions)
    assert len(predicted_memory_ids) >= 1

    metrics = evaluate_retrieval_case(
        query=qa_item.question,
        predicted_turn_ids=predicted_memory_ids,
        gold_turn_ids=["s1__event_summary", "s1__session_summary", "s1__obs_0"],
        k=3,
    )

    assert "hit@3" in metrics
    assert "recall@3" in metrics
    assert "mrr" in metrics
