import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import pytest


@pytest.fixture
def locomo_raw_sample():
    return {
        "sample_id": "sample_001",
        "qa": [
            {
                "question": "Calvin 之前准备投稿哪个会议？",
                "answer": "ACL",
                "evidence": ["D1:1"],
                "category": 2,
            },
            {
                "question": "Calvin 后来完成了什么？",
                "answer": "实验",
                "evidence": ["D2:1"],
                "category": 2,
            },
        ],
        "conversation": {
            "speaker_a": "Calvin",
            "speaker_b": "Dave",
            "session_1_date_time": "09:00 AM on 10 January, 2024",
            "session_1": [
                {
                    "speaker": "Calvin",
                    "dia_id": "D1:1",
                    "text": "我最近在准备 ACL 的论文投稿。",
                },
                {
                    "speaker": "Dave",
                    "dia_id": "D1:2",
                    "text": "明白了，你现在的重点是 ACL 投稿。",
                },
                {
                    "speaker": "Calvin",
                    "dia_id": "D1:3",
                    "text": "我希望两周内把实验补完。",
                },
            ],
            "session_2_date_time": "08:00 PM on 20 January, 2024",
            "session_2": [
                {
                    "speaker": "Calvin",
                    "dia_id": "D2:1",
                    "text": "实验我已经做完了，接下来准备写作。",
                },
                {
                    "speaker": "Dave",
                    "dia_id": "D2:2",
                    "text": "很好，现在可以进入写作阶段。",
                },
            ],
        },
        "event_summary": "用户讨论了 ACL 论文投稿计划，随后更新实验进展。",
        "session_summary": "用户计划投稿 ACL，之后完成实验并开始准备写作。",
        "observation": [
            "用户正在准备 ACL 论文。",
            "用户计划两周内完成实验。",
            "用户的 ACL 论文实验已经完成。",
        ],
    }


@pytest.fixture
def locomo_json_path(tmp_path: Path, locomo_raw_sample):
    path = tmp_path / "locomo_sample.json"
    path.write_text(
        json.dumps(locomo_raw_sample, ensure_ascii=False),
        encoding="utf-8",
    )
    return path