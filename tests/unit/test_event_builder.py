from src.adapters.locomo_adapter import load_locomo_sample
from src.memory.writer import build_memory_units
from src.memory.event_builder import build_events


def test_event_contains_memory_ids(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    assert len(events) == 2

    for event in events:
        assert event.event_id
        assert isinstance(event.memory_ids, list)
        assert len(event.memory_ids) >= 1


def test_each_memory_is_assigned_to_one_event(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    event_ids = {e.event_id for e in events}
    for m in memories:
        assert m.event_id in event_ids

    membership_count = {}
    for e in events:
        for mid in e.memory_ids:
            membership_count[mid] = membership_count.get(mid, 0) + 1

    for m in memories:
        assert membership_count[m.memory_id] == 1


def test_event_time_range_covers_its_memories(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    mem_by_id = {m.memory_id: m for m in memories}

    for e in events:
        start, end = e.time_range
        assert start <= end

        for mid in e.memory_ids:
            mt = mem_by_id[mid].timestamp
            assert start <= mt <= end


def test_event_repr_can_be_built(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    for e in events:
        assert e.event_repr is not None
        assert len(e.event_repr) > 0


def test_first_week_uses_session_as_weak_event_boundary(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)
    events = build_events(sample, memories)

    session_ids = {s.session_id for s in sample.sessions}
    event_ids = {e.event_id for e in events}
    assert len(event_ids) == len(session_ids)
    assert event_ids == session_ids

