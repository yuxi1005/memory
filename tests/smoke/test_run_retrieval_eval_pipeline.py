import json
from pathlib import Path

from src.pipelines.run_retrieval_eval import run_eval


def test_run_retrieval_eval_pipeline():
    data_path = Path("data/raw/locomo/locomo10.json")
    output_dir = Path("outputs/test_metrics")

    summary, case_results, summary_path, cases_path = run_eval(
        data_path=data_path,
        output_dir=output_dir,
        top_events=2,
        top_memories=3,
    )

    assert summary["num_samples"] > 0
    assert summary["num_cases"] > 0

    assert "global" in summary
    assert "two_stage" in summary

    assert "hit@3" in summary["global"]
    assert "recall@3" in summary["global"]
    assert "mrr" in summary["global"]

    assert "hit@3" in summary["two_stage"]
    assert "recall@3" in summary["two_stage"]
    assert "mrr" in summary["two_stage"]

    assert len(case_results) > 0
    assert summary_path.exists()
    assert cases_path.exists()

    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    saved_cases = json.loads(cases_path.read_text(encoding="utf-8"))

    assert saved_summary["num_cases"] == summary["num_cases"]
    assert len(saved_cases) == len(case_results)