"""AU-3: who spoke when, from one distant microphone."""

from .der import DerResult, diarization_error_rate
from .types import Segment
from .vad import VadConfig, energy_vad

__version__ = "0.1.0"
__all__ = [
    "DerResult",
    "Segment",
    "VadConfig",
    "diarization_error_rate",
    "energy_vad",
    "__version__",
]
