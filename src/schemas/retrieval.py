from dataclasses import dataclass, field
from typing import List


@dataclass
class ScoredEvent:
    event_id: str
    score: float


@dataclass
class ScoredMemory:
    memory_id: str
    content: str
    score: float


@dataclass
class RetrievalResult:
    ranked_events: List[ScoredEvent] = field(default_factory=list)
    ranked_memories: List[ScoredMemory] = field(default_factory=list)

    # 兼容旧测试：保留这两个字段
    candidate_event_count: int = 0
    candidate_memory_count: int = 0

    # 新增：更真实的候选规模统计
    pre_topk_candidate_event_count: int = 0
    pre_topk_candidate_memory_count: int = 0
    final_returned_event_count: int = 0
    final_returned_memory_count: int = 0