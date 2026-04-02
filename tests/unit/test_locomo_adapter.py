from src.adapters.locomo_adapter import load_locomo_sample


def test_locomo_sample_can_be_loaded(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)

    assert sample.sample_id == "sample_001"
    assert len(sample.sessions) == 2
    assert len(sample.qa) == 2


def test_sessions_are_sorted_by_timestamp(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)

    timestamps = [s.timestamp for s in sample.sessions]
    assert timestamps == sorted(timestamps)


def test_each_turn_has_session_id_and_speaker(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)

    all_turns = [turn for session in sample.sessions for turn in session.turns]
    assert len(all_turns) == 5

    for turn in all_turns:
        assert turn.turn_id
        assert turn.session_id
        assert turn.speaker in {"user", "assistant"}
        assert isinstance(turn.text, str)
        assert turn.text.strip() != ""


def test_qa_contains_question_answer_and_evidence(locomo_json_path):
    sample = load_locomo_sample(locomo_json_path)

    assert len(sample.qa) == 2
    for item in sample.qa:
        assert item.question.strip() != ""
        assert item.answer.strip() != ""
        assert isinstance(item.evidence_turn_ids, list)
        assert len(item.evidence_turn_ids) >= 1

