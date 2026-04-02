import json
import re
from datetime import datetime
from pathlib import Path

from src.schemas.dialogue import QAItem, Sample, Session, Turn


def _parse_locomo_datetime(value: str) -> datetime:
    """
    例如:
    '11:53 am on 23 March, 2023'
    """
    return datetime.strptime(value.strip(), "%I:%M %p on %d %B, %Y")


def _normalize_speaker(name: str, speaker_a: str, speaker_b: str) -> str:
    """
    为了兼容你前面测试里 speaker in {'user', 'assistant'} 的约定，
    这里把 speaker_a 映射为 user，speaker_b 映射为 assistant。
    后面如果你想保留原名，也可以再改 schema。
    """
    if name == speaker_a:
        return "user"
    if name == speaker_b:
        return "assistant"
    return name


def load_locomo_dataset(path: str | Path):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        # 兼容单样本文件
        return [raw]

    raise TypeError(f"Unsupported LoCoMo file format: {type(raw)}")


def load_locomo_sample(path: str | Path, index: int = 0) -> Sample:
    dataset = load_locomo_dataset(path)
    raw = dataset[index]

    conversation = raw["conversation"]
    speaker_a = conversation.get("speaker_a", "speaker_a")
    speaker_b = conversation.get("speaker_b", "speaker_b")

    sessions = []
    session_keys = sorted(
        [k for k in conversation.keys() if re.fullmatch(r"session_\d+", k)],
        key=lambda x: int(x.split("_")[1]),
    )

    for session_key in session_keys:
        session_no = session_key.split("_")[1]
        session_id = f"s{session_no}"

        time_key = f"session_{session_no}_date_time"
        timestamp = _parse_locomo_datetime(conversation[time_key])

        turns = []
        for turn_raw in conversation.get(session_key, []):
            original_speaker = turn_raw.get("speaker", "")
            turns.append(
                Turn(
                    turn_id=turn_raw["dia_id"],
                    session_id=session_id,
                    speaker=_normalize_speaker(original_speaker, speaker_a, speaker_b),
                    text=turn_raw["text"],
                )
            )

        sessions.append(
            Session(
                session_id=session_id,
                timestamp=timestamp,
                event_summary=raw.get("event_summary", ""),
                session_summary=raw.get("session_summary", ""),
                observations=raw.get("observation", []),
                turns=turns,
            )
        )

    sessions.sort(key=lambda s: s.timestamp)

    qa_items = []
    for item in raw.get("qa", []):
        qa_items.append(
            QAItem(
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                category=str(item.get("category", "")),
                evidence_turn_ids=item.get("evidence", []),
            )
        )

    return Sample(
        sample_id=raw.get("sample_id", f"sample_{index}"),
        sessions=sessions,
        qa=qa_items,
    )