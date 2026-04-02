from src.schemas.retrieval import RetrievalResult, ScoredMemory, ScoredEvent
from src.retrieval.similarity import lexical_overlap_score

def global_retrieve(query: str, memories: list, top_memories: int = 5, eta: float = 0.5) -> RetrievalResult:
    scored_memories = []
    for m in memories:
        # 公式：Score_m(q, t) = eta * R(q, m) + (1 - eta) * A_m(t)
        r_qm = lexical_overlap_score(query, m.content)
        a_m = m.importance  # 用 importance 暂代激活值
        score_m = eta * r_qm + (1.0 - eta) * a_m
        scored_memories.append(ScoredMemory(m.memory_id, m.content, score_m))

    scored_memories.sort(key=lambda x: x.score, reverse=True)
    ranked_memories = scored_memories[:top_memories]

    result = RetrievalResult(ranked_memories=ranked_memories)
    result.pre_topk_candidate_memory_count = len(memories)
    result.final_returned_memory_count = len(ranked_memories)
    return result

def two_stage_retrieve(
    query: str, 
    events: list, 
    memories: list, 
    top_events: int = 3, 
    top_memories: int = 5,
    eta: float = 0.5,
    gamma: float = 0.5
) -> RetrievalResult:
    
    # 建立 memory 快速查找字典
    mem_dict = {m.memory_id: m for m in memories}

    # === 第一阶段：事件层粗排 ===
    scored_events = []
    for e in events:
        # 1. 算 R(q, e)
        r_qe = lexical_overlap_score(query, e.event_repr)
        
        # 2. 算 V_e(t): 事件内所有记忆的最大激活值
        event_mems = [mem_dict[mid] for mid in e.memory_ids if mid in mem_dict]
        v_e = max([m.importance for m in event_mems]) if event_mems else 0.0
        
        # 3. 核心公式: Score_e(q, t) = gamma * R(q, e) + (1 - gamma) * V_e(t)
        score_e = gamma * r_qe + (1.0 - gamma) * v_e
        scored_events.append(ScoredEvent(e.event_id, e.event_repr, score_e))

    scored_events.sort(key=lambda x: x.score, reverse=True)
    top_k_events = scored_events[:top_events]
    
    # === 第二阶段：记忆层精排 ===
    candidate_memory_ids = set()
    for ev in top_k_events:
        event_obj = next((e for e in events if e.event_id == ev.event_id), None)
        if event_obj:
            candidate_memory_ids.update(event_obj.memory_ids)

    candidate_memories = [m for m in memories if m.memory_id in candidate_memory_ids]

    scored_memories = []
    for m in candidate_memories:
        # 核心公式: Score_m(q, t) = eta * R(q, m) + (1 - eta) * A_m(t)
        r_qm = lexical_overlap_score(query, m.content)
        a_m = m.importance 
        score_m = eta * r_qm + (1.0 - eta) * a_m
        scored_memories.append(ScoredMemory(m.memory_id, m.content, score_m))

    scored_memories.sort(key=lambda x: x.score, reverse=True)
    ranked_memories = scored_memories[:top_memories]

    result = RetrievalResult(ranked_memories=ranked_memories, ranked_events=top_k_events)
    result.pre_topk_candidate_event_count = len(events)
    result.pre_topk_candidate_memory_count = len(candidate_memories)
    result.final_returned_event_count = len(top_k_events)
    result.final_returned_memory_count = len(ranked_memories)
    return result