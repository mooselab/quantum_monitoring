"""Circuits of the four configurations of the noise evaluation.

- qmon: the batch circuit with a first read, reset and replay of every
  mid-circuit checkpoint, a second read after U_q^dagger, reset and a second
  replay; replay gates are those of the circuit under test (CUT);
- statistical: one prefix circuit per checkpoint, ending in a measurement;
- projection: one projection assertion per checkpoint in the batch;
- dynamic_ancilla: one dynamic-ancilla assertion per checkpoint in the batch,
  with one ancilla that is measured and reset after every checkpoint.
Barriers are removed from every circuit.
"""
import gzip
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

from rq3_manifest import apply_manifest_slot, circuit_qasm_sha256, slot_lookup
from rq3_matched_batch import MatchedPlan, build_batch
from rq3_two_read_checkpoint import (
    FIRST_READ_CODE, CheckpointPlan, add_second_reads, bind_replay, check_second_read_unitaries,
    second_read_unitaries, unitaries_payload,
)
from rq3_two_read_checkpoint import build_batch as build_qmon_batch
from rq4_noise_model import BASIS, TRANSPILER_SEED

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "inputs" / "rq3_detection_dataset.json.gz"
MANIFEST = ROOT / "inputs" / "rq3_single_error_manifest.json"
CIRCUITS = ROOT / "inputs" / "rq4_circuits.txt"
METHODS = ("qmon", "statistical", "projection", "dynamic_ancilla")
# Largest QMon batch width of the RQ4 circuits.
WIDTH_CAP = 12
# Largest number of qubits of an executed circuit.
QUBIT_LIMIT = 14


@lru_cache(maxsize=1)
def _dataset():
    """The detection dataset, read once."""
    with gzip.open(DATASET, "rb") as stream:
        return json.loads(stream.read().decode())


@lru_cache(maxsize=1)
def _manifest():
    """The single-fault manifest, read once."""
    return json.loads(MANIFEST.read_text())


def read_circuit_list(path=CIRCUITS):
    """Circuit names of a list file, one per line."""
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def strip_barriers(circuit):
    """Copy of ``circuit`` without its barriers."""
    output = QuantumCircuit(*circuit.qregs, *circuit.cregs)
    output.global_phase = circuit.global_phase
    for inst in circuit.data:
        if inst.operation.name == "barrier":
            continue
        output.append(inst.operation, inst.qubits, inst.clbits)
    return output


def qmon_width(saved):
    """Qubits of the widest QMon batch of a stored plan."""
    return saved["original_qubits"] + max(b["cost"] for b in saved["batches"])


def select_circuits(width_cap=WIDTH_CAP):
    """Sorted circuit names whose plan has one batch and whose QMon batch uses at most ``width_cap`` qubits."""
    dataset = _dataset()
    names = []
    for name in sorted(dataset["circuits"]):
        saved = dataset["circuits"][name]["plan"]
        if len(saved["batches"]) == 1 and qmon_width(saved) <= width_cap:
            names.append(name)
    return names


def load_circuit(name):
    """Return the original circuit, its deployment plan and its mutants that change the output."""
    entry = _dataset()["circuits"][name]
    path = ROOT / "quantum_circuits" / name
    qc = QuantumCircuit.from_qasm_file(str(path))
    saved = entry["plan"]
    if circuit_qasm_sha256(qc) != saved["source_qasm_sha256"]:
        raise ValueError(f"{name}: original circuit differs from the stored plan")
    plan = MatchedPlan(qc, saved)
    if len(plan.batches) != 1:
        raise ValueError(f"{name}: the noise evaluation requires a single batch")
    return qc, plan, [m for m in entry["mutants"] if not m["slot"]["output_equivalent"]]


def mutant_circuits(qc, name, entries):
    """Rebuild every mutant of ``name`` and check its hash."""
    lookup = slot_lookup(_manifest())
    out = []
    for item in entries:
        slot = lookup[(name, item["slot"]["seed"], item["slot"]["ordinal"])]
        if slot != item["slot"]:
            raise ValueError(f"{name}: dataset slot differs from the manifest")
        mutant = apply_manifest_slot(qc, slot)
        if circuit_qasm_sha256(mutant) != slot["mutant_qasm_sha256"]:
            raise ValueError(f"{name}: mutant hash mismatch {slot['slot_id']}")
        out.append({
            "id": slot["slot_id"], "circuit": mutant,
            "metadata": {"sample": slot["slot_id"], "mutation_seed": slot["seed"],
                         "candidate_covered": bool(item["candidate_covered"])},
        })
    return out


def kak_template(template):
    """Resynthesize the unitary part of a dynamic-ancilla assertion with the KAK decomposition.

    The measurement and reset are kept. The new unitary is checked against the
    old one up to global phase, and its CX count against the level-0 expansion.
    """
    body = QuantumCircuit(template.num_qubits)
    tail = []
    for inst in template.data:
        if inst.operation.name in ("measure", "reset"):
            tail.append(inst)
        elif tail:
            raise ValueError("Unexpected gate after the assertion measurement")
        else:
            body.append(inst.operation, [template.find_bit(q).index for q in inst.qubits])
    expanded = transpile(body, basis_gates=BASIS, optimization_level=0, seed_transpiler=TRANSPILER_SEED)
    synthesized = transpile(body, basis_gates=BASIS, optimization_level=3, seed_transpiler=TRANSPILER_SEED)
    if not Operator(synthesized).equiv(Operator(body)):
        raise ValueError("KAK resynthesis changed the assertion unitary")
    if synthesized.count_ops().get("cx", 0) > expanded.count_ops().get("cx", 0):
        raise ValueError("Resynthesis increased the CX count")
    output = QuantumCircuit(template.num_qubits, template.num_clbits)
    for inst in synthesized.data:
        output.append(inst.operation, [synthesized.find_bit(q).index for q in inst.qubits])
    for inst in tail:
        output.append(inst.operation, [template.find_bit(q).index for q in inst.qubits],
                      [template.find_bit(c).index for c in inst.clbits])
    return output


def install_kak_templates(plan):
    """Replace every dynamic-ancilla template of ``plan`` by its KAK form, once."""
    for node in plan.nodes:
        if node not in plan.templates["dynamic_ancilla"]:
            plan.templates["dynamic_ancilla"][node] = kak_template(plan.template("dynamic_ancilla", node))
        elif not getattr(plan, "_kak_installed", False):
            plan.templates["dynamic_ancilla"][node] = kak_template(plan.templates["dynamic_ancilla"][node])
    plan._kak_installed = True


def plan_templates_payload(plan):
    """JSON form of the KAK templates of ``plan``, ordered by checkpoint.

    Every instruction is [name, parameters, qubits, classical bits] in one
    list: ["rz", angle, qubit], ["cx", control, target], ["measure", qubit, bit].
    """
    install_kak_templates(plan)
    payload = []
    for node in plan.nodes:
        template = plan.templates["dynamic_ancilla"][node]
        payload.append({"node": list(node), "gates": [
            [inst.operation.name, *(float(p) for p in inst.operation.params),
             *(template.find_bit(q).index for q in inst.qubits),
             *(template.find_bit(c).index for c in inst.clbits)]
            for inst in template.data]})
    return payload


def _body_and_tail(template):
    """Circuit of the gates before the measurement of an assertion, and the instructions from there on."""
    body, tail = QuantumCircuit(template.num_qubits), []
    for inst in template.data:
        qubits = [template.find_bit(q).index for q in inst.qubits]
        if inst.operation.name in ("measure", "reset"):
            tail.append((inst.operation.name, qubits, [template.find_bit(c).index for c in inst.clbits]))
        elif tail:
            raise ValueError("Unexpected gate after the assertion measurement")
        else:
            body.append(inst.operation, qubits)
    return body, tail


def use_templates_payload(plan, payload):
    """Use the stored templates for the dynamic-ancilla assertions of ``plan``.

    They are checked first: one per checkpoint, gates of the basis, the
    unitary of the assertion up to global phase, its CX count against the
    level-0 expansion, and its measurement and reset.
    """
    stored = {tuple(item["node"]): item["gates"] for item in payload}
    if len(stored) != len(payload) or sorted(stored) != plan.nodes:
        raise ValueError("The stored templates are not one per checkpoint")
    templates = {}
    for node, gates in stored.items():
        reference = plan.template("dynamic_ancilla", node)
        template = QuantumCircuit(reference.num_qubits, reference.num_clbits)
        for name, *arguments in gates:
            if name not in BASIS + ["measure", "reset"]:
                raise ValueError(f"Stored template of {node} has the instruction {name}")
            getattr(template, name)(*arguments)
        body, tail = _body_and_tail(template)
        expected, expected_tail = _body_and_tail(reference)
        if tail != expected_tail or not Operator(body).equiv(Operator(expected)):
            raise ValueError(f"Stored template of {node} differs from the assertion")
        expanded = transpile(expected, basis_gates=BASIS, optimization_level=0, seed_transpiler=TRANSPILER_SEED)
        if body.count_ops().get("cx", 0) > expanded.count_ops().get("cx", 0):
            raise ValueError(f"Stored template of {node} has more CX gates than the level-0 expansion")
        templates[node] = template
    plan.templates["dynamic_ancilla"].update(templates)
    plan._kak_installed = True


def family_size(plan, method):
    """Number of tested reads: 2 K_mid + K_final for QMon, the checkpoint count for the assertions."""
    if method == "qmon":
        return len(plan.nodes) + len(mid_nodes(plan))
    return len(plan.nodes)


def mid_nodes(plan):
    """Sorted deployed mid-circuit checkpoints; final readouts are excluded."""
    return sorted((g["gate_index"], q) for g in plan.saved["monitor_groups"] for q in g["qubits"])


def plan_unitaries(plan):
    """{mid-circuit checkpoint: U_q^dagger} of the original circuit, computed once per plan."""
    if getattr(plan, "_second_read_unitaries", None) is None:
        reference = SimpleNamespace(qc=plan.qc, emitted=mid_nodes(plan))
        udag = second_read_unitaries(reference)
        check_second_read_unitaries(udag, reference)
        plan._second_read_unitaries = udag
    return plan._second_read_unitaries


def plan_unitaries_payload(plan):
    """JSON form of the second-read unitaries of ``plan``."""
    return unitaries_payload(plan_unitaries(plan))


def use_unitaries_payload(plan, payload):
    """Use the stored unitaries for the second reads of ``plan``.

    They are checked first: one per mid-circuit checkpoint, unitary, mapping
    the checkpoint state of the original circuit to |0>.
    """
    udag = {tuple(item["node"]): np.array([[complex(re, im) for re, im in row] for row in item["udag"]])
            for item in payload}
    if len(udag) != len(payload):
        raise ValueError("Duplicate node in the stored unitaries")
    check_second_read_unitaries(udag, SimpleNamespace(qc=plan.qc, emitted=mid_nodes(plan)))
    plan._second_read_unitaries = udag


def checkpoint_plan(plan):
    """Checkpoints and replay trees of the stored plan for the QMon batches, built once per plan."""
    if getattr(plan, "_checkpoint_plan", None) is None:
        plan._checkpoint_plan = CheckpointPlan(plan.qc, plan.saved["circuit"], plan.saved)
    return plan._checkpoint_plan


def qmon_batch(circuit, plan, batch_id, operations):
    """QMon batch circuit of ``circuit`` with the first and second read of every mid-circuit checkpoint.

    ``operations`` are the replay operations of ``circuit``. Returns the
    circuit, the classical bit of every checkpoint of the batch (first read
    or final readout) and {mid-circuit checkpoint: classical bit of its
    second read}.
    """
    reference = checkpoint_plan(plan)
    monitored = build_qmon_batch(circuit, reference, operations, batch_id)
    mids = [node for node in reference.emitted if node[0] in reference.batches[batch_id]["nodes"]]
    two_read, labels = add_second_reads(monitored, mids, plan_unitaries(plan))
    # Mid-circuit reads use the classical bits after those of the source circuit; the labels follow them.
    reads = [(two_read.find_bit(inst.qubits[0]).index, two_read.find_bit(inst.clbits[0]).index)
             for inst in two_read.data if inst.operation.name == "measure"]
    reads = [(qubit, bit) for qubit, bit in reads if bit >= circuit.num_clbits]
    if [qubit for qubit, _ in reads] != [label[1] for label in labels]:
        raise ValueError("QMon read labels differ from the mid-circuit measurements")
    first, second = {}, {}
    for (gate, qubit, code), (_, bit) in zip(labels, reads):
        (first if code == FIRST_READ_CODE else second)[(gate, qubit)] = bit
    # Final readouts keep the classical bits of the source circuit.
    for node in plan.batches[batch_id]:
        if node in first:
            continue
        matching = [inst for inst in plan.qc.data if inst.operation.name == "measure"
                    and plan.qc.find_bit(inst.qubits[0]).index == node[1]]
        if batch_id != 0 or len(matching) != 1:
            raise ValueError("Ambiguous final readout")
        first[node] = plan.qc.find_bit(matching[0].clbits[0]).index
    if set(first) != set(plan.batches[batch_id]) or sorted(second) != sorted(mids):
        raise ValueError("QMon reads differ from the deployed checkpoints")
    return two_read, [first[node] for node in plan.batches[batch_id]], second


def method_circuits(circuit, plan, method, operations=None):
    """Yield ``(index, nodes, circuit, bits)`` for every batch.

    Statistical assertions yield one prefix circuit per checkpoint. A QMon
    batch lists its first reads and final readouts, then its second reads in
    sorted order.
    """
    if method != "statistical":
        for batch_id, nodes in enumerate(plan.batches):
            if method == "qmon":
                qc, bits, second = qmon_batch(circuit, plan, batch_id, operations)
                nodes = list(nodes) + sorted(second)
                bits = bits + [second[node] for node in sorted(second)]
            else:
                qc = build_batch(circuit, plan, method, batch_id)
                bits = list(range(len(nodes)))
            yield batch_id, nodes, qc, bits
    else:
        for index, node in enumerate(plan.nodes):
            prefix = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
            prefix.global_phase = circuit.global_phase
            for inst in circuit.data[:node[0]+1]:
                prefix.append(inst.operation,
                              [circuit.find_bit(q).index for q in inst.qubits],
                              [circuit.find_bit(c).index for c in inst.clbits])
            single = SimpleNamespace(batches=[[node]], template=plan.template)
            qc = build_batch(prefix, single, method, 0)
            yield index, [node], qc, [0]


def executions(circuit, plan, method):
    """Return the executions of ``method`` on ``circuit``.

    Each entry has its index, the tested nodes, the circuit without barriers
    and the classical bit of every node. A QMon entry lists the first reads
    and final readouts of the batch in plan order, then the second reads in
    sorted order, and names the read of every node in "reads".
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    operations = None
    if method == "dynamic_ancilla":
        install_kak_templates(plan)
    if method == "qmon":
        operations, _ = bind_replay(checkpoint_plan(plan), circuit)
    mids = set(mid_nodes(plan))
    out = []
    for index, nodes, qc, bits in method_circuits(circuit, plan, method, operations):
        unit = {"execution": index, "nodes": [list(n) for n in nodes], "bits": list(bits)}
        if method == "qmon":
            checkpoints = len(plan.batches[index])
            unit["reads"] = (["first" if tuple(n) in mids else "final" for n in nodes[:checkpoints]]
                             + ["second"] * (len(nodes) - checkpoints))
        unit["circuit"] = strip_barriers(qc)
        if unit["circuit"].num_qubits > QUBIT_LIMIT:
            raise ValueError(f"Circuit exceeds {QUBIT_LIMIT} qubits")
        out.append(unit)
    expected = plan.batches if method != "statistical" else [[n] for n in plan.nodes]
    expected = [list(batch) + (sorted(set(map(tuple, batch)) & mids) if method == "qmon" else [])
                for batch in expected]
    if [[tuple(n) for n in u["nodes"]] for u in out] != [[tuple(n) for n in b] for b in expected]:
        raise ValueError("The circuits changed the checkpoint assignment")
    return out
