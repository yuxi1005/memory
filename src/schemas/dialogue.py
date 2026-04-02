from dataclasses import dataclass, field
from datetime import datetime
from typing import List


@dataclass
class Turn:
    turn_id: str
    session_id: str
    speaker: str
    text: str


@dataclass
class Session:
    session_id: str
    timestamp: datetime
    event_summary: str
    session_summary: str
    observations: List[str] = field(default_factory=list)
    turns: List[Turn] = field(default_factory=list)


@dataclass
class QAItem:
    question: str
    answer: str
    category: str
    evidence_turn_ids: List[str] = field(default_factory=list)


@dataclass
class Sample:
    sample_id: str
    sessions: List[Session] = field(default_factory=list)
    qa: List[QAItem] = field(default_factory=list)