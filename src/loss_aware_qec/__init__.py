"""3-qubit repetition memory with loss sensors: majority vs loss-aware decoding."""

from .decoders import loss_aware_decode, majority_decode
from .experiment import (
    DecoderMetrics,
    ExperimentConfig,
    ExperimentResult,
    run_experiment,
)

__all__ = [
    "DecoderMetrics",
    "ExperimentConfig",
    "ExperimentResult",
    "loss_aware_decode",
    "majority_decode",
    "run_experiment",
]
