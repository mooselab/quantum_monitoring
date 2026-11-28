"""Simulated noise from the median calibration values of FakeMontrealV2.

The profile holds T1, T2, gate durations and depolarizing parameters,
measurement assignment errors, and the reset duration and error.
``NoiseChannels`` scales them and inserts the error channels into a circuit.
"""
import argparse
import json
import math
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import average_gate_fidelity
from qiskit_aer.noise import (
    NoiseModel, ReadoutError, depolarizing_error, pauli_error,
    thermal_relaxation_error,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "inputs" / "rq4_noise_profile.json"
BASIS = ["rz", "sx", "x", "id", "cx"]
TRANSPILER_SEED = 1729
RESET_DURATION_S = 1e-6
RESET_ERROR = .001


def snapshot_profile():
    """Return the noise profile computed from the FakeMontrealV2 snapshot.

    T1, T2, durations and errors are medians over the qubits or gates; T2 is
    at most 2*T1.
    """
    from qiskit_ibm_runtime.fake_provider import FakeMontrealV2

    backend = FakeMontrealV2()
    props = backend.properties()
    median = lambda values: float(np.median(values))
    t1 = median([props.t1(q) for q in range(backend.num_qubits)])
    t2 = min(median([props.t2(q) for q in range(backend.num_qubits)]), 2 * t1)
    gates = {}
    for name in BASIS:
        entries = [g for g in props.gates if g.gate == name]
        if not entries:
            raise ValueError(f"Missing snapshot gate: {name}")
        duration = median([props.gate_length(name, g.qubits) for g in entries])
        infidelity = median([props.gate_error(name, g.qubits) for g in entries])
        nq = 2 if name == "cx" else 1
        thermal = thermal_relaxation_error(t1, t2, duration)
        if nq == 2:
            thermal = thermal.tensor(thermal)
        fidelity = float(average_gate_fidelity(thermal.to_quantumchannel()))
        # Depolarizing part of the calibrated gate error after thermal relaxation.
        depolarizing = max(0., (fidelity - (1 - infidelity)) / (fidelity - 1 / 2**nq))
        gates[name] = {"duration_s": duration, "average_infidelity": infidelity,
                       "depolarizing_parameter": depolarizing,
                       "thermal_infidelity": 1 - fidelity}

    def qubit_median(name):
        return median([next(p.value for p in qs if p.name == name)
                       for qs in props.qubits])

    return {
        "source": "qiskit_ibm_runtime.fake_provider.FakeMontrealV2",
        "source_package_version": version("qiskit-ibm-runtime"),
        "calibration_date": props.last_update_date.isoformat(),
        "t1_s": t1, "t2_s": t2, "gates": gates,
        "readout_0_to_1": qubit_median("prob_meas1_prep0"),
        "readout_1_to_0": qubit_median("prob_meas0_prep1"),
        "measurement_duration_s": median([props.readout_length(q) for q in range(backend.num_qubits)]),
        "reset_duration_s": RESET_DURATION_S, "reset_error": RESET_ERROR,
    }


def check_profile(profile):
    """Return ``profile`` after checking 0 < T2 <= 2*T1."""
    if not 0 < profile["t2_s"] <= 2 * profile["t1_s"]:
        raise ValueError("T2 must be positive and at most 2*T1")
    return profile


def load_profile(path=PROFILE):
    """Read a noise profile from a JSON file."""
    return check_profile(json.loads(Path(path).read_text()))


class NoiseChannels:
    """Error channels of one profile at one noise scale."""

    def __init__(self, profile, scale):
        self.profile = check_profile(profile)
        self.scale = float(scale)
        if not math.isfinite(self.scale) or self.scale < 0:
            raise ValueError("Noise scale must be finite and nonnegative")
        self.readout = NoiseModel()
        if scale:
            p01 = scale * profile["readout_0_to_1"]
            p10 = scale * profile["readout_1_to_0"]
            if max(p01, p10, scale * profile["reset_error"]) > 1:
                raise ValueError("Scaled probability exceeds one")
            self.readout.add_all_qubit_readout_error(ReadoutError([[1-p01, p01], [p10, 1-p10]]))

    @lru_cache(maxsize=4096)
    def thermal(self, duration):
        """Thermal relaxation over ``duration`` at this scale, or None."""
        if not self.scale or duration <= 0:
            return None
        return thermal_relaxation_error(self.profile["t1_s"] / self.scale,
                                        self.profile["t2_s"] / self.scale, duration)

    @lru_cache(maxsize=16)
    def gate_error(self, name):
        """Depolarizing error, then thermal relaxation, of the gate ``name`` at this scale, or None."""
        if not self.scale:
            return None
        gate = self.profile["gates"][name]
        nq = 2 if name == "cx" else 1
        thermal = self.thermal(gate["duration_s"])
        if thermal is not None and nq == 2:
            thermal = thermal.tensor(thermal)
        probability = self.scale * gate["depolarizing_parameter"]
        if probability > 1:
            raise ValueError("Scaled depolarizing parameter exceeds one")
        depolarizing = depolarizing_error(probability, nq) if probability else None
        if thermal is None:
            return depolarizing
        return thermal if depolarizing is None else depolarizing.compose(thermal)

    def compile(self, circuit):
        """Translate ``circuit`` to the native gates and insert the error channels.

        An instruction starts when all its qubits are available; a waiting
        qubit relaxes. A gate is followed by its error channel, a measurement
        and a reset by relaxation over their duration, and a reset also by its
        X error.
        """
        native = transpile(circuit, basis_gates=BASIS, optimization_level=0,
                           seed_transpiler=TRANSPILER_SEED)
        output = QuantumCircuit(native.num_qubits, native.num_clbits)
        output.global_phase = native.global_phase
        available = [0.] * native.num_qubits
        written = set()

        def relax(duration, qubit):
            channel = self.thermal(duration)
            if channel is not None:
                output.append(channel.to_instruction(), [qubit])

        for inst in native.data:
            name = inst.operation.name
            qs = [native.find_bit(q).index for q in inst.qubits]
            cs = [native.find_bit(c).index for c in inst.clbits]
            if (name not in BASIS + ["measure", "reset"]
                    or getattr(inst.operation, "condition", None) is not None):
                raise ValueError(f"Unsupported timed instruction: {name}")
            if not qs or (cs and name != "measure"):
                raise ValueError(f"Unsupported classical instruction: {name}")
            start = max(available[q] for q in qs)
            for q in qs:
                relax(max(0., start - available[q]), q)
            if name == "measure":
                if written.intersection(cs):
                    raise ValueError("A classical bit is written twice")
                written.update(cs)
                duration = self.profile["measurement_duration_s"]
                output.append(inst.operation, qs, cs)
                for q in qs:
                    relax(duration, q)
            elif name == "reset":
                duration = self.profile["reset_duration_s"]
                output.append(inst.operation, qs, cs)
                for q in qs:
                    relax(duration, q)
                p = self.scale * self.profile["reset_error"]
                if p:
                    output.append(pauli_error([("X", p), ("I", 1-p)]).to_instruction(), qs)
            else:
                duration = self.profile["gates"][name]["duration_s"]
                output.append(inst.operation, qs, cs)
                error = self.gate_error(name)
                if error is not None:
                    output.append(error.to_instruction(), qs)
            for q in qs:
                available[q] = start + duration
        return output


def simulate(circuit, profile, scale, shots, seed):
    """Run ``shots`` noisy shots of ``circuit`` on one thread and return the counts."""
    from qiskit_aer import AerSimulator

    channels = NoiseChannels(profile, scale)
    compiled = channels.compile(circuit)
    backend = AerSimulator(method="statevector", noise_model=channels.readout,
                           max_parallel_threads=1, max_parallel_shots=1,
                           max_memory_mb=8192, shot_branching_enable=False)
    result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(str(result.status))
    counts = result.get_counts()
    if sum(counts.values()) != shots:
        raise RuntimeError("Simulator returned an incomplete shot count")
    return counts


if __name__ == "__main__":
    argparse.ArgumentParser(description="Print the noise profile of the FakeMontrealV2 snapshot as JSON.").parse_args()
    print(json.dumps(snapshot_profile(), indent=1, sort_keys=True))
