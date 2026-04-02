from src.adapters.locomo_adapter import load_locomo_sample
from src.memory.writer import build_memory_units


def test_memory_unit_has_required_fields(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    assert len(memories) > 0

    for m in memories:
        assert m.memory_id
        assert isinstance(m.content, str)
        assert m.content.strip() != ""
        assert m.timestamp is not None
        assert m.event_id
        assert m.memory_type in {"todo", "non-todo"}
        assert isinstance(m.importance, (int, float))
        assert isinstance(m.activation, (int, float))


def test_memory_unit_belongs_to_exactly_one_event(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    for m in memories:
        assert m.event_id is not None
        assert isinstance(m.event_id, str)
        assert m.event_id.strip() != ""


def test_first_week_defaults_to_non_todo(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    assert all(m.memory_type == "non-todo" for m in memories)


def test_non_todo_memory_has_no_required_ddl(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    for m in memories:
        if m.memory_type == "non-todo":
            assert m.ddl is None


def test_memory_contents_include_summaries_or_observations(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    contents = [m.content for m in memories]
    assert any("ACL 论文" in c for c in contents)
    assert any("实验已经完成" in c or "实验已完成" in c for c in contents)



def test_writer_includes_turn_level_memories(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    memory_ids = [m.memory_id for m in memories]
    assert "s1__turn_D1_1" in memory_ids
    assert "s1__turn_D1_2" in memory_ids
    assert "s2__turn_D2_1" in memory_ids


def test_memory_count_matches_current_writer_strategy(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)
    memories = build_memory_units(sample)

    assert len(memories) > 0

    memory_ids = [m.memory_id for m in memories]
    assert "s1__turn_D1_1" in memory_ids
    assert "s1__turn_D1_2" in memory_ids
    assert "s1__turn_D1_3" in memory_ids
    assert "s2__turn_D2_1" in memory_ids
    assert "s2__turn_D2_2" in memory_ids