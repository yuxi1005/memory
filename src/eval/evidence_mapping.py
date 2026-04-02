def _safe_turn_id(turn_id: str) -> str:
    return turn_id.replace(":", "_")


def evidence_turn_ids_to_memory_ids(sample, memories, evidence_turn_ids):
    """
    先走最稳的直接映射：
    D1:1 -> s1__turn_D1_1

    只要 writer.py 已经把 turn 写成 memory，这个映射就很稳定。
    """
    memory_ids = {m.memory_id for m in memories}

    turn_to_session = {}
    for session in sample.sessions:
        for turn in session.turns:
            turn_to_session[turn.turn_id] = session.session_id

    gold_memory_ids = []
    for turn_id in evidence_turn_ids:
        session_id = turn_to_session.get(turn_id)
        if session_id is None:
            continue

        candidate = f"{session_id}__turn_{_safe_turn_id(turn_id)}"
        if candidate in memory_ids:
            gold_memory_ids.append(candidate)

    return gold_memory_ids