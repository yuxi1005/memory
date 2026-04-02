from src.eval.retrieval_metrics import (
    evaluate_retrieval_case,
    hit_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)


def test_hit_at_k_is_computed():
    gold = ["t1"]
    pred = ["t3", "t1", "t5"]

    assert hit_at_k(pred, gold, k=1) == 0.0
    assert hit_at_k(pred, gold, k=2) == 1.0
    assert hit_at_k(pred, gold, k=3) == 1.0


def test_recall_at_k_is_computed():
    gold = ["t1", "t4"]
    pred = ["t4", "t2", "t1"]

    assert recall_at_k(pred, gold, k=1) == 0.5
    assert recall_at_k(pred, gold, k=2) == 0.5
    assert recall_at_k(pred, gold, k=3) == 1.0


def test_mrr_is_computed():
    gold = ["t1"]
    pred = ["t3", "t2", "t1"]

    assert mean_reciprocal_rank(pred, gold) == 1 / 3


def test_eval_output_contains_query_prediction_and_gold():
    result = evaluate_retrieval_case(
        query="用户之前准备投稿哪个会议？",
        predicted_turn_ids=["t3", "t1"],
        gold_turn_ids=["t1"],
        k=2,
    )

    assert result["query"] == "用户之前准备投稿哪个会议？"
    assert result["predicted_turn_ids"] == ["t3", "t1"]
    assert result["gold_turn_ids"] == ["t1"]
    assert "hit@2" in result
    assert "recall@2" in result
    assert "mrr" in result


def test_eval_handles_empty_prediction():
    result = evaluate_retrieval_case(
        query="一个没有召回结果的问题",
        predicted_turn_ids=[],
        gold_turn_ids=["t1"],
        k=3,
    )

    assert result["hit@3"] == 0.0
    assert result["recall@3"] == 0.0
    assert result["mrr"] == 0.0


def test_recall_is_zero_when_gold_is_empty():
    assert recall_at_k(["t1", "t2"], [], k=2) == 0.0