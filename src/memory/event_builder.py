from src.schemas.event import Event


def build_events(sample, memories):
    memory_ids_by_event = {}
    memory_time_by_event = {}
    memory_texts_by_event = {}

    for m in memories:
        memory_ids_by_event.setdefault(m.event_id, []).append(m.memory_id)
        memory_time_by_event.setdefault(m.event_id, []).append(m.timestamp)
        memory_texts_by_event.setdefault(m.event_id, []).append(m.content)

    events = []
    for session in sample.sessions:
        event_id = session.session_id
        times = memory_time_by_event.get(event_id, [session.timestamp])
        texts = memory_texts_by_event.get(event_id, [])

        events.append(
            Event(
                event_id=event_id,
                title=session.event_summary or session.session_summary or event_id,
                time_range=(min(times), max(times)),
                memory_ids=memory_ids_by_event.get(event_id, []),
                event_repr=" ".join(texts).strip(),
            )
        )

    return events