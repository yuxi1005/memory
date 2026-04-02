from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, List, Tuple


@dataclass
class Event:
    event_id: str
    title: str
    time_range: Tuple[datetime, datetime]
    memory_ids: List[str] = field(default_factory=list)
    event_repr: Any = None