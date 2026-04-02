def hit_at_k(predicted_ids, gold_ids, k):
    pred_topk = predicted_ids[:k]
    return 1.0 if any(x in gold_ids for x in pred_topk) else 0.0


def recall_at_k(predicted_ids, gold_ids, k):
    if not gold_ids:
        return 0.0
    pred_topk = predicted_ids[:k]
    hit_count = sum(1 for x in gold_ids if x in pred_topk)
    return hit_count / len(gold_ids)


def mean_reciprocal_rank(predicted_ids, gold_ids):
    for idx, item in enumerate(predicted_ids, start=1):
        if item in gold_ids:
            return 1.0 / idx
    return 0.0


def evaluate_retrieval_case(query, predicted_turn_ids, gold_turn_ids, k):
    return {
        "query": query,
        "predicted_turn_ids": predicted_turn_ids,
        "gold_turn_ids": gold_turn_ids,
        f"hit@{k}": hit_at_k(predicted_turn_ids, gold_turn_ids, k),
        f"recall@{k}": recall_at_k(predicted_turn_ids, gold_turn_ids, k),
        "mrr": mean_reciprocal_rank(predicted_turn_ids, gold_turn_ids),
    }