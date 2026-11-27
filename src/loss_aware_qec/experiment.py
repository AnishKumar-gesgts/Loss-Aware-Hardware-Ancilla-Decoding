"""Run the memory experiment and score both decoders."""

from dataclasses import dataclass

from qiskit import transpile
from qiskit_aer import AerSimulator

from .circuit import NUM_DATA_QUBITS, build_memory_circuit, build_sensor_noise_model
from .decoders import loss_aware_decode, majority_decode


@dataclass(frozen=True)
class ExperimentConfig:
    """One benchmark point: loss rate, sensor readout error, shots, seed."""

    loss_probability: float = 0.2
    false_positive_probability: float = 0.01
    false_negative_probability: float = 0.01
    shots_per_input: int = 5_000
    seed: int = 7


@dataclass(frozen=True)
class DecoderMetrics:
    """Shot totals for one decoder; abstain = returned None."""

    correct: int
    incorrect: int
    abstained: int

    @property
    def total(self) -> int:
        return self.correct + self.incorrect + self.abstained

    @property
    def success_rate(self) -> float:
        """correct / all shots (abstain counts as failure)."""
        return self.correct / self.total

    @property
    def coverage(self) -> float:
        """Fraction of shots that got a decoded value."""
        return (self.correct + self.incorrect) / self.total

    @property
    def conditional_accuracy(self) -> float | None:
        """correct / decoded shots; None if nothing decoded."""
        decoded = self.correct + self.incorrect
        return self.correct / decoded if decoded else None


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    standard: DecoderMetrics
    loss_aware: DecoderMetrics
    counts_by_input: dict[int, dict[str, int]]  # logical value -> Qiskit counts


def parse_measurement(outcome: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Qiskit count key -> (data bits c0-c2, loss flags c3-c5)."""
    # Qiskit keys are c5..c0 (high to low), so reverse to index by qubit.
    bits = tuple(int(bit) for bit in reversed(outcome.replace(" ", "")))
    return bits[:NUM_DATA_QUBITS], bits[NUM_DATA_QUBITS:]


def _score(counts_by_input: dict[int, dict[str, int]], loss_aware: bool) -> DecoderMetrics:
    correct = incorrect = abstained = 0
    for logical_value, counts in counts_by_input.items():
        for outcome, frequency in counts.items():
            data_bits, loss_flags = parse_measurement(outcome)
            decoded = (
                loss_aware_decode(data_bits, loss_flags)
                if loss_aware
                else majority_decode(data_bits)
            )
            if decoded is None:
                abstained += frequency
            elif decoded == logical_value:
                correct += frequency
            else:
                incorrect += frequency
    return DecoderMetrics(correct, incorrect, abstained)


def run_experiment(config: ExperimentConfig = ExperimentConfig()) -> ExperimentResult:
    """Run logical 0 and logical 1 (equal shots), then score both decoders."""
    simulator = AerSimulator(
        noise_model=build_sensor_noise_model(
            config.false_positive_probability,
            config.false_negative_probability,
        )
    )

    counts_by_input: dict[int, dict[str, int]] = {}
    for logical_value in (0, 1):
        circuit = build_memory_circuit(logical_value, config.loss_probability)
        compiled = transpile(circuit, simulator, optimization_level=0)
        # Seed differs per input so the two runs are independent but reproducible.
        result = simulator.run(
            compiled,
            shots=config.shots_per_input,
            seed_simulator=config.seed + logical_value,
        ).result()
        counts_by_input[logical_value] = dict(result.get_counts(compiled))

    return ExperimentResult(
        config=config,
        standard=_score(counts_by_input, loss_aware=False),
        loss_aware=_score(counts_by_input, loss_aware=True),
        counts_by_input=counts_by_input,
    )
