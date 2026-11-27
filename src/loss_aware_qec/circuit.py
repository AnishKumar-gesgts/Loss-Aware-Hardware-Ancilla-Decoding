"""Repetition-memory circuit with one loss sensor per data qubit."""

from math import asin, sqrt

from qiskit import QuantumCircuit
from qiskit_aer.noise import NoiseModel, ReadoutError

NUM_DATA_QUBITS = 3
NUM_SENSOR_QUBITS = 3


def build_memory_circuit(logical_value: int, loss_probability: float) -> QuantumCircuit:
    """Encode |L>, damp each data qubit into its sensor, measure all 6 qubits."""
    # q0-q2 = data, q3-q5 = sensors; ci measures qi.
    n = NUM_DATA_QUBITS + NUM_SENSOR_QUBITS
    circuit = QuantumCircuit(n, n, name=f"logical_{logical_value}")

    # Encode: |000> or |111> on data, sensors |000>.
    if logical_value == 1:
        circuit.x(0)
    circuit.cx(0, 1)
    circuit.cx(0, 2)
    circuit.barrier()

    # Damping (dilation): |1,0> -> sqrt(1-p)|1,0> + sqrt(p)|0,1>.
    # Sensor = 1 marks a jump; |0,0> is unchanged.
    theta = 2.0 * asin(sqrt(loss_probability))
    for data_qubit in range(NUM_DATA_QUBITS):
        sensor_qubit = NUM_DATA_QUBITS + data_qubit
        circuit.cry(theta, data_qubit, sensor_qubit)
        circuit.cx(sensor_qubit, data_qubit)
    circuit.barrier()

    # Measure: c0-c2 = data bits, c3-c5 = loss flags.
    circuit.measure(range(n), range(n))
    return circuit


def build_sensor_noise_model(
    false_positive_probability: float,
    false_negative_probability: float,
) -> NoiseModel:
    """Readout error on sensors only (data readout stays ideal)."""
    # Row = true sensor value, column = reported value.
    sensor_error = ReadoutError(
        [
            [1.0 - false_positive_probability, false_positive_probability],
            [false_negative_probability, 1.0 - false_negative_probability],
        ]
    )
    noise_model = NoiseModel()
    for sensor_qubit in range(NUM_DATA_QUBITS, NUM_DATA_QUBITS + NUM_SENSOR_QUBITS):
        noise_model.add_readout_error(sensor_error, [sensor_qubit])
    return noise_model
