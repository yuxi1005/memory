import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from src.adapters.locomo_adapter import load_locomo_dataset, load_locomo_sample
from src.eval.evidence_mapping import evidence_turn_ids_to_memory_ids
from src.eval.retrieval_metrics import hit_at_k, recall_at_k, mean_reciprocal_rank
from src.memory.event_builder import build_events
from src.memory.writer import build_memory_units
from src.retrieval.two_stage import global_retrieve, two_stage_retrieve

def _avg(values):
    return sum(values) / len(values) if values else 0.0

def _evaluate_predictions(predicted_ids, gold_ids, k):
    return {
        f"hit@{k}": hit_at_k(predicted_ids, gold_ids, k=k),
        f"recall@{k}": recall_at_k(predicted_ids, gold_ids, k=k),
        "mrr": mean_reciprocal_rank(predicted_ids, gold_ids),
    }

def run_eval(
    data_path,
    output_dir="outputs/metrics",
    top_events=3,
    top_memories=5,
    include_turns=True,
    include_event_summary=True,
    include_session_summary=True,
    include_observations=True,
    max_cases=30  # <--- 新增：只跑前 30 个问题，快速验证
):
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    k = top_memories

    raw_dataset = load_locomo_dataset(data_path)
    memory_config = {
        "include_turns": bool(include_turns),
        "include_event_summary": bool(include_event_summary),
        "include_session_summary": bool(include_session_summary),
        "include_observations": bool(include_observations),
    }

    case_results = []
    global_hit_k, global_mrr, global_pre_mem_counts = [], [], []
    two_stage_hit_k, two_stage_mrr, two_stage_pre_mem_counts = [], [], []

    skipped_cases = 0
    cases_processed = 0

    for idx in range(len(raw_dataset)):
        sample = load_locomo_sample(data_path, index=idx)
        memories = build_memory_units(sample, **memory_config)
        events = build_events(sample, memories)

        for qa_item in sample.qa:
            if cases_processed >= max_cases:
                break

            gold_memory_ids = evidence_turn_ids_to_memory_ids(
                sample=sample,
                memories=memories,
                evidence_turn_ids=qa_item.evidence_turn_ids,
            )
            if not gold_memory_ids:
                skipped_cases += 1
                continue

            # --- Global Retrieve (传入 eta) ---
            global_result = global_retrieve(
                query=qa_item.question,
                memories=memories,
                top_memories=top_memories,
                eta=0.5
            )
            global_predicted_ids = [m.memory_id for m in global_result.ranked_memories]
            g_metrics = _evaluate_predictions(global_predicted_ids, gold_memory_ids, k=k)
            
            global_hit_k.append(g_metrics[f"hit@{k}"])
            global_mrr.append(g_metrics["mrr"])
            global_pre_mem_counts.append(global_result.pre_topk_candidate_memory_count)

            # --- Two-Stage Retrieve (传入 eta, gamma) ---
            two_stage_result = two_stage_retrieve(
                query=qa_item.question,
                events=events,
                memories=memories,
                top_events=top_events,
                top_memories=top_memories,
                eta=0.5,
                gamma=0.5
            )
            two_stage_predicted_ids = [m.memory_id for m in two_stage_result.ranked_memories]
            ts_metrics = _evaluate_predictions(two_stage_predicted_ids, gold_memory_ids, k=k)
            
            two_stage_hit_k.append(ts_metrics[f"hit@{k}"])
            two_stage_mrr.append(ts_metrics["mrr"])
            two_stage_pre_mem_counts.append(two_stage_result.pre_topk_candidate_memory_count)

            cases_processed += 1

        if cases_processed >= max_cases:
            break

    summary = {
        "global": {
            f"hit@{k}": _avg(global_hit_k),
            "mrr": _avg(global_mrr),
            "avg_pre_topk_candidate_memory_count": _avg(global_pre_mem_counts),
        },
        "two_stage": {
            f"hit@{k}": _avg(two_stage_hit_k),
            "mrr": _avg(two_stage_mrr),
            "avg_pre_topk_candidate_memory_count": _avg(two_stage_pre_mem_counts),
        }
    }
    return summary, None, None, None

def main():
    configs = [
        {"name": "A. Only Turns", "kwargs": {"include_turns": True, "include_event_summary": False, "include_session_summary": False, "include_observations": False}},
        {"name": "B. Turns + Summaries", "kwargs": {"include_turns": True, "include_event_summary": True, "include_session_summary": True, "include_observations": False}},
        {"name": "C. All (Full Noise)", "kwargs": {"include_turns": True, "include_event_summary": True, "include_session_summary": True, "include_observations": True}}
    ]

    print("开始执行 Fast Eval (前 30 个问题)...\n")
    results = []
    
    for cfg in configs:
        summary, _, _, _ = run_eval(
            data_path="data/raw/locomo/locomo10.json",
            top_events=3,
            top_memories=5,
            max_cases=30,  # 快速模式
            **cfg["kwargs"]
        )
        results.append((cfg["name"], summary))

    print("\n" + "="*100)
    print(f"{'Configuration':<22} | {'Global Hit@5':<12} | {'Two-Stage Hit@5':<15} | {'Global MRR':<10} | {'Two-Stage MRR':<13}")
    print("-" * 100)
    
    for name, summary in results:
        g_hit = summary["global"]["hit@5"]
        t_hit = summary["two_stage"]["hit@5"]
        g_mrr = summary["global"]["mrr"]
        t_mrr = summary["two_stage"]["mrr"]
        
        print(f"{name:<22} | {g_hit:<12.4f} | {t_hit:<15.4f} | {g_mrr:<10.4f} | {t_mrr:<13.4f}")
    print("="*100)

if __name__ == "__main__":
    main()