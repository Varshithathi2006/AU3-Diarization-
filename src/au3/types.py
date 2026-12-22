"""Small shared data types for the AU-3 diarization project."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One speaker segment, in seconds from the start of the recording."""

    speaker: str
    start: float
    end: float

    def __post_init__(self) -> None:
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise ValueError("speaker must be a non-empty string")
        if not (math.isfinite(self.start) and math.isfinite(self.end)):
            raise ValueError("segment start/end must be finite")
        if self.start < 0:
            raise ValueError("segment start must be >= 0")
        if self.end <= self.start:
            raise ValueError("segment end must be greater than start")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict[str, float | str]:
        return {"speaker": self.speaker, "start": self.start, "end": self.end}
