from src.schemas.memory import MemoryUnit

def _flatten_to_texts(value):
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        texts = []
        for item in value:
            texts.extend(_flatten_to_texts(item))
        return texts
    if isinstance(value, dict):
        texts = []
        for _, v in value.items():
            texts.extend(_flatten_to_texts(v))
        return texts
    text = str(value).strip()
    return [text] if text else []

def _safe_turn_id(turn_id: str) -> str:
    return turn_id.replace(":", "_")

def build_memory_units(
    sample,
    include_turns=True,
    include_event_summary=True,
    include_session_summary=True,
    include_observations=True,
):
    memories = []
    
    seen_event_summaries = set()
    seen_session_summaries = set()
    seen_observations = set()

    for session in sample.sessions:
        event_id = session.session_id
        
        # 1. 处理 Event Summary (降低 Importance 为 0.2)
        if include_event_summary:
            raw_event_summary = getattr(session, "event_summary", getattr(sample, "event_summary", None))
            event_summary_texts = _flatten_to_texts(raw_event_summary)
            for text in event_summary_texts:
                if text and text not in seen_event_summaries:
                    seen_event_summaries.add(text)
                    memories.append(
                        MemoryUnit(
                            memory_id=f"{event_id}__event_summary_{len(seen_event_summaries)}",
                            content=text,
                            timestamp=session.timestamp,
                            event_id=event_id,
                            memory_type="non-todo",
                            ddl=None,
                            importance=0.2,  # <--- 修改点：作为静态 A_m(t)
                            activation=0.0,
                        )
                    )
        
        # 2. 处理 Session Summary (降低 Importance 为 0.2)
        if include_session_summary:
            raw_session_summary = getattr(session, "session_summary", getattr(sample, "session_summary", None))
            session_summary_texts = _flatten_to_texts(raw_session_summary)
            for text in session_summary_texts:
                if text and text not in seen_session_summaries:
                    seen_session_summaries.add(text)
                    memories.append(
                        MemoryUnit(
                            memory_id=f"{event_id}__session_summary_{len(seen_session_summaries)}",
                            content=text,
                            timestamp=session.timestamp,
                            event_id=event_id,
                            memory_type="non-todo",
                            ddl=None,
                            importance=0.2,  # <--- 修改点
                            activation=0.0,
                        )
                    )
        
        # 3. 处理 Observations (降低 Importance 为 0.2)
        if include_observations:
            raw_observations = getattr(session, "observations", getattr(sample, "observation", None))
            observation_texts = _flatten_to_texts(raw_observations)
            for text in observation_texts:
                if text and text not in seen_observations:
                    seen_observations.add(text)
                    memories.append(
                        MemoryUnit(
                            memory_id=f"{event_id}__obs_{len(seen_observations)}",
                            content=text,
                            timestamp=session.timestamp,
                            event_id=event_id,
                            memory_type="non-todo",
                            ddl=None,
                            importance=0.2,  # <--- 修改点
                            activation=0.0,
                        )
                    )
        
        # 4. 处理 Turns (真实原话，Importance 保持 1.0)
        if include_turns:
            for turn in session.turns:
                memories.append(
                    MemoryUnit(
                        memory_id=f"{event_id}__turn_{_safe_turn_id(turn.turn_id)}",
                        content=turn.text,
                        timestamp=session.timestamp,
                        event_id=event_id,
                        memory_type="non-todo",
                        ddl=None,
                        importance=1.0,  # <--- 修改点：原话享有最高优先级
                        activation=0.0,
                    )
                )
    return memories