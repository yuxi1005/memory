from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class MemoryUnit:
    memory_id: str
    content: str
    timestamp: datetime
    event_id: str
    memory_type: str  # "todo" | "non-todo"
    ddl: Optional[datetime]
    importance: float
    activation: float