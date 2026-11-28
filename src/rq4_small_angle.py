"""Variants of the small-angle sweep: parameter faults and phase faults at three rotation gates per circuit.

A parameter fault adds +delta or -delta to the angle of the selected RX, RY
or RZ gate. A phase fault replaces an RX or RY gate R(theta) by the single
gate Rz(delta) R(theta). Every variant replaces one instruction at its
original index.
"""
from pathlib import Path

import numpy as np
from qiskit.circuit.library import UGate

from mps_analysis import causal_cone
from rq3_eval import monitored_nodes
from rq3_manifest import circuit_qasm_sha256

ROOT = Path(__file__).resolve().parents[1]
CIRCUITS = ROOT / "inputs" / "rq4_small_angle_circuits.txt"
DELTAS = (0.02, 0.05, 0.1, 0.2, 0.5)
PHASE_DELTAS = (0.2, 0.5)


def select_sites(qc, deployed_nodes, candidate_nodes):
    """Select three RX/RY/RZ gates of ``qc`` from the source order and the checkpoint cones.

    With at least two rotations that are deployed checkpoints: the first and
    last of these, then the last other rotation outside all deployed backward
    causal cones, or the last other rotation. Otherwise: the first, middle
    (index len // 2) and last rotation.
    """
    deployed = set(deployed_nodes)
    candidates = set(candidate_nodes)
    cones = {node: causal_cone(qc, *node)[0] for node in deployed | candidates}
    rotations = []
    for index, instruction in enumerate(qc.data):
        operation = instruction.operation
        if operation.name not in ("rx", "ry", "rz"):
            continue
        if (len(instruction.qubits) != 1 or len(operation.params) != 1
                or instruction.clbits):
            raise ValueError(f"Unsupported rotation site at source index {index}")
        qubit = qc.find_bit(instruction.qubits[0]).index
        covered = [list(node) for node in sorted(deployed) if index in cones[node]]
        candidate_covered = [list(node) for node in sorted(candidates) if index in cones[node]]
        rotations.append({
            "gate_index": index, "qubit": qubit, "gate_name": operation.name,
            "site_is_checkpoint": (index, qubit) in deployed,
            "deployment_covered": bool(covered),
            "candidate_covered": bool(candidate_covered),
        })
    if len(rotations) < 3:
        raise ValueError("Each circuit requires at least three RX/RY/RZ sites")
    deployed_rotations = [site for site in rotations if site["site_is_checkpoint"]]
    if len(deployed_rotations) >= 2:
        selected = [deployed_rotations[0], deployed_rotations[-1]]
        selected_indices = {site["gate_index"] for site in selected}
        remaining = [site for site in rotations if site["gate_index"] not in selected_indices]
        uncovered = [site for site in remaining if not site["deployment_covered"]]
        selected.append((uncovered or remaining)[-1])
    else:
        selected = [rotations[0], rotations[len(rotations) // 2], rotations[-1]]
    return selected


def variants(qc, plan, name):
    """Return ``[{"id", "circuit", "metadata"}]`` for every fault of one circuit."""
    sites = select_sites(qc, plan.nodes, sorted(monitored_nodes(qc)))
    out = []
    for site in sites:
        index, qubit, gate_name = site["gate_index"], site["qubit"], site["gate_name"]
        instruction = qc.data[index]
        operation = instruction.operation
        if (operation.name != gate_name or len(operation.params) != 1
                or [qc.find_bit(q).index for q in instruction.qubits] != [qubit] or instruction.clbits):
            raise ValueError(f"{name}: selected site changed at index {index}")
        theta = float(operation.params[0])
        base = {"gate_index": index, "qubit": qubit, "gate_name": gate_name,
                "candidate_covered": site["candidate_covered"]}
        for delta in DELTAS:
            for sign, signed in (("minus", -delta), ("plus", delta)):
                candidate = qc.copy()
                replaced = operation.copy()
                replaced.params = [theta + signed]
                candidate.data[index] = instruction.replace(operation=replaced)
                ident = f"{gate_name}_g{index}_{sign}{delta:g}"
                out.append({"id": ident, "circuit": candidate, "metadata": {
                    **base, "sample": ident, "fault": "parameter",
                    "delta_rad": signed,
                    "variant_qasm_sha256": circuit_qasm_sha256(candidate)}})
        if gate_name in ("rx", "ry"):
            for delta in PHASE_DELTAS:
                candidate = qc.copy()
                if gate_name == "ry":
                    replaced = UGate(theta, delta, 0.0)            # Rz(delta) Ry(theta)
                else:
                    replaced = UGate(theta, delta - np.pi / 2, np.pi / 2)  # Rz(delta) Rx(theta)
                candidate.data[index] = instruction.replace(operation=replaced)
                ident = f"{gate_name}_g{index}_phase{delta:g}"
                out.append({"id": ident, "circuit": candidate, "metadata": {
                    **base, "sample": ident, "fault": "phase",
                    "delta_rad": delta,
                    "variant_qasm_sha256": circuit_qasm_sha256(candidate)}})
    ids = [v["id"] for v in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate variant identifiers")
    return out
