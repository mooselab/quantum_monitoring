"""QMon checkpoints with a first and a second read, executed on a circuit under test (CUT).

The deployed checkpoints, expected states, backward causal cones and batches
come from the stored deployment plan of the original circuit. Replay blocks
use the gates and parameters of the CUT at the planned instruction indices.
In a batch circuit every mid-circuit checkpoint is read in the computational
basis (first read), reset and replayed, read again after U_q^dagger (second
read), then reset together with its replay ancillas and replayed once more.
Eligible final readouts are tested once, in the first batch.
"""
import contextlib
import copy
import io

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from scipy.stats import binomtest

from circuits_selection import dfs_quantum_circuit, standard_final_read_nodes, transformation
from mps_analysis import causal_cone
from rq3_eval import marginals, monitored_nodes
from rq3_manifest import circuit_qasm_sha256
from rq3_matched_batch import checked_plan
from rq3_realexec_eval import (
    ALPHA, DETERMINISTIC_EPS, INSTRUMENTATION_INTERNAL_QUBIT_LIMIT, SHOTS, _seed32,
)
from rq3_trajectory_sampler import sample_joint_trajectory_dfs
from utilities import generate_monitoring_circuit, generate_new_operation_list

PURITY_TOL = 1e-9
# Literals that enter the batch seeds, the shot-table hashes and the batch circuits of the stored records.
BATCH_SEED_LABELS = ("qmon-basis", "dual")
FIRST_READ_CODE, SECOND_READ_CODE = "z", "a"
READ_NAMES = {FIRST_READ_CODE: "first", SECOND_READ_CODE: "second"}
SECOND_READ_GATE_LABEL = "adapt_{}_{}"
SECOND_READ_REGISTER = "mc2"
# Metadata keys set by utilities.generate_monitoring_circuit.
MONITOR_GROUPS_KEY = "qmon_monitor_groups"
REPLAY_CHECKED_KEY = "qmon_replay_fail_closed"


def instruction_signature(circuit, instruction):
    """Name, parameters, qubit and bit indices of one instruction."""
    return {
        "name": instruction.operation.name,
        "params": [float(value) for value in instruction.operation.params],
        "qubits": [circuit.find_bit(q).index for q in instruction.qubits],
        "clbits": [circuit.find_bit(c).index for c in instruction.clbits],
    }


def _validate_builtin_operation(operation):
    """Check that a gate rebuilt from its name and parameters has the same operator."""
    if (operation.name in ("measure", "reset", "barrier", "delay")
            or operation.num_qubits not in (1, 2)):
        return
    builtin = QuantumCircuit(operation.num_qubits)
    method = getattr(builtin, operation.name, None)
    if not callable(method):
        return
    try:
        if (operation.num_clbits
                or getattr(operation, "condition", None) is not None):
            raise ValueError("Nonunitary or conditional operation")
        method(*operation.params, *range(operation.num_qubits))
        if (len(builtin.data) != 1
                or builtin.data[0].operation.num_qubits != operation.num_qubits
                or builtin.data[0].clbits
                or [builtin.find_bit(q).index for q in builtin.data[0].qubits]
                != list(range(operation.num_qubits))
                or not Operator(operation).equiv(
                    Operator(builtin), rtol=1e-12, atol=1e-12)):
            raise ValueError("Operation differs from its builtin replay")
    except Exception as exc:
        raise ValueError(
            f"Replay operator mismatch for {operation.name!r}: {exc}"
        ) from exc


def validate_layout(reference, tested):
    """Return the instruction indices where the CUT differs from the original circuit.

    Both circuits must have the same instructions on the same operands; a
    changed instruction must be a one- or two-qubit unitary gate.
    """
    if (reference.num_qubits != tested.num_qubits
            or reference.num_clbits != tested.num_clbits
            or len(reference.data) != len(tested.data)):
        raise ValueError("Circuit-under-test layout differs from the original circuit")
    changed = []
    for index, (original, actual) in enumerate(zip(reference.data, tested.data)):
        a, b = instruction_signature(reference, original), instruction_signature(tested, actual)
        if a["qubits"] != b["qubits"] or a["clbits"] != b["clbits"]:
            raise ValueError(f"Changed operand layout at source instruction {index}")
        if getattr(actual.operation, "condition", None) is not None:
            raise ValueError("Conditional source operations are not supported")
        _validate_builtin_operation(original.operation)
        _validate_builtin_operation(actual.operation)
        if a != b:
            if (a["name"] in ("measure", "reset", "barrier", "delay")
                    or b["name"] in ("measure", "reset", "barrier", "delay")
                    or len(a["qubits"]) not in (1, 2) or a["clbits"]):
                raise ValueError(f"Changed instruction {index} is not a one- or two-qubit unitary gate")
            changed.append(index)
    return changed


class CheckpointPlan:
    """Checkpoints, expected probabilities, cones and replay trees of a stored deployment plan.

    qc          original circuit
    emitted     deployed mid-circuit checkpoints as (gate, qubit), sorted
    lastgate    eligible final readouts as (gate, qubit), sorted
    qmon_nodes  emitted + lastgate, sorted
    batches     batches of the stored plan
    p1e         {candidate: probability of measuring 1 in the original circuit}
    cone        {candidate: gate indices of its backward causal cone}
    """

    def __init__(self, qc, key, saved_plan):
        self.qc, self.key = qc, key
        self.stored = copy.deepcopy(checked_plan(saved_plan))
        if (self.stored["circuit"] != key
                or circuit_qasm_sha256(qc) != self.stored["source_qasm_sha256"]):
            raise ValueError("Original circuit differs from the stored plan")
        self.qmax = self.stored["qmax"]
        self.nodes = sorted(monitored_nodes(qc))
        self.lastgate = sorted(standard_final_read_nodes(qc, self.nodes))
        self.emitted = sorted((g["gate_index"], q)
                              for g in self.stored["monitor_groups"] for q in g["qubits"])
        self.qmon_nodes = sorted(self.emitted + self.lastgate)
        self.checkpoint_count = len(self.qmon_nodes)
        self.batches = copy.deepcopy(self.stored["batches"])
        if (len(self.nodes) != self.stored["all_monitorable_checkpoint_count"]
                or self.checkpoint_count != self.stored["deployed_checkpoint_count"]
                or len(self.lastgate) != self.stored["deployed_final_read_count"]
                or len(self.emitted) != self.stored["deployed_mid_checkpoint_count"]
                or len(set(self.qmon_nodes)) != self.checkpoint_count
                or not set(self.qmon_nodes) <= set(self.nodes)):
            raise ValueError("Checkpoint inventory differs from the stored deployment")
        rho = marginals(qc, self.nodes)
        self.p1e = {nd: float(rho[nd][1, 1].real) for nd in self.nodes}
        self.cone = {nd: set(causal_cone(qc, *nd)[0]) for nd in self.nodes}
        self.reference_operations = {key: []}
        for gate, qubit in self.emitted:
            path = dfs_quantum_circuit(qc, qubit, gate, set(), [])
            replay = transformation(qc, qubit, path, [])
            if not replay:
                raise ValueError(f"Checkpoint {(gate, qubit)} has an empty replay")
            self.reference_operations[key].append([
                gate, qc.data[gate].operation.name, qubit,
                1-self.p1e[(gate, qubit)], self.p1e[(gate, qubit)], replay,
            ])


def bind_replay(plan, tested):
    """Put the CUT's gates and parameters into the replay trees of the original circuit.

    Returns (replay operations for utilities.generate_monitoring_circuit, changed instruction indices).
    """
    changed = validate_layout(plan.qc, tested)
    def bind_tree(tree):
        result = []
        for gate in tree:
            index = gate[0]
            original = instruction_signature(plan.qc, plan.qc.data[index])
            actual = instruction_signature(tested, tested.data[index])
            if (gate[1] != original["name"] or list(gate[2]) != original["params"]
                    or list(gate[3]) != original["qubits"]):
                raise ValueError(f"Replay tree gate {index} differs from the original circuit")
            result.append([index, actual["name"], list(actual["params"]), list(gate[3])]
                          + [bind_tree(nested) for nested in gate[4:]])
        return result

    operations = {plan.key: [
        [operation[0], tested.data[operation[0]].operation.name,
         *operation[2:5], bind_tree(operation[-1])]
        for operation in plan.reference_operations[plan.key]
    ]}
    return operations, changed


def _validate_replay_blocks(tested, mon, groups):
    """Check that the batch circuit is the CUT plus, after each monitored gate, measure, reset and its replay block."""
    by_gate = {group["gate_index"]: group for group in groups}
    cursor = 0
    monitor_bit = tested.num_clbits

    def consume(expected):
        nonlocal cursor
        if (cursor >= len(mon.data)
                or instruction_signature(mon, mon.data[cursor]) != expected):
            raise ValueError(f"Batch instruction {cursor} is not the expected CUT instruction, read or reset")
        cursor += 1

    for source_index, instruction in enumerate(tested.data):
        consume(instruction_signature(tested, instruction))
        group = by_gate.get(source_index)
        if group is None:
            continue
        members = set(group["qubits"])
        ordered_members = [tested.find_bit(q).index for q in instruction.qubits
                           if tested.find_bit(q).index in members]
        if len(ordered_members) != len(members):
            raise ValueError("Monitor members do not match the source operands")
        for qubit in ordered_members:
            consume({"name": "measure", "params": [], "qubits": [qubit],
                     "clbits": [monitor_bit]})
            consume({"name": "reset", "params": [], "qubits": [qubit],
                     "clbits": []})
            monitor_bit += 1
        stop = cursor + len(group["replay_source_gate_indices"])
        if (stop > len(mon.data)
                or tuple(group["replay_data_indices"]) != tuple(range(cursor, stop))):
            raise ValueError("Replay indices do not match the physical replay block")
        cursor = stop
    if cursor != len(mon.data) or monitor_bit != mon.num_clbits:
        raise ValueError("Emitted program has unaccounted replay operations or monitor bits")


def build_batch(tested, plan, operations, batch_id):
    """Emit one batch circuit of the CUT with a first read, reset and CUT replay at each of its checkpoints.

    The emitted circuit is checked against the stored plan: width, monitor
    groups, replay sources, ancilla allocation and replay gates.
    """
    batch = plan.batches[batch_id]
    with contextlib.redirect_stdout(io.StringIO()):
        mon = generate_monitoring_circuit(
            tested, plan.key, operations, INSTRUMENTATION_INTERNAL_QUBIT_LIMIT,
            {"picked_nodes": set(batch["nodes"])},
        )
    mon.global_phase = tested.global_phase
    if (type(batch["cost"]) is not int or batch["cost"] < 0
            or mon.num_qubits != tested.num_qubits + batch["cost"]
            or mon.num_qubits > plan.qmax):
        raise ValueError("Emitted width differs from the stored batch cost")
    groups = mon.metadata[MONITOR_GROUPS_KEY]
    if [group["gate_index"] for group in groups] != sorted(batch["nodes"]):
        raise ValueError("Emitted monitor groups differ from the stored plan")
    expected_members = {g["gate_index"]: tuple(g["qubits"])
                        for g in plan.stored["monitor_groups"]}
    ancilla_offset = 0
    for group in groups:
        gi = group["gate_index"]
        if tuple(group["qubits"]) != expected_members[gi]:
            raise ValueError("Emitted monitor members differ from the stored plan")
        expected_sources = set()
        for operation in plan.reference_operations[plan.key]:
            if operation[0] == gi:
                expected_sources.update(g[0] for g in
                                        generate_new_operation_list(operation[-1], gi, {})[gi])
        source_indices = group["replay_source_gate_indices"]
        data_indices = group["replay_data_indices"]
        if (list(source_indices) != sorted(expected_sources)
                or len(source_indices) != len(data_indices)):
            raise ValueError("Replay omitted, duplicated or reordered a source gate")
        source_qubits = {plan.qc.find_bit(q).index for index in expected_sources
                         for q in plan.qc.data[index].qubits}
        ancilla_count = len(source_qubits - set(group["qubits"]))
        ancilla_stop = ancilla_offset + ancilla_count
        expected_slice = tuple(range(ancilla_offset, ancilla_stop))
        expected_ancillas = tuple(tested.num_qubits + offset for offset in expected_slice)
        if (ancilla_stop > batch["cost"]
                or tuple(group["ancilla_slice"]) != expected_slice
                or tuple(group["ancilla_qubits"]) != expected_ancillas
                or any(q >= mon.num_qubits for q in expected_ancillas)):
            raise ValueError("Replay ancilla slice violates fresh allocation, bounds or cost")
        ancilla_offset = ancilla_stop
        mapping = {q: q for q in group["qubits"]}
        for source_index, data_index in zip(source_indices, data_indices):
            if (type(data_index) is not int or not 0 <= data_index < len(mon.data)):
                raise ValueError("Replay data index is outside the physical circuit")
            source = instruction_signature(tested, tested.data[source_index])
            emitted = instruction_signature(mon, mon.data[data_index])
            if (source["name"] != emitted["name"] or source["params"] != emitted["params"]
                    or source["clbits"] or emitted["clbits"]
                    or len(source["qubits"]) != len(emitted["qubits"])):
                raise ValueError(f"Replay does not copy the tested operation at {source_index}")
            _validate_builtin_operation(tested.data[source_index].operation)
            _validate_builtin_operation(mon.data[data_index].operation)
            for source_q, emitted_q in zip(source["qubits"], emitted["qubits"]):
                if source_q in mapping and mapping[source_q] != emitted_q:
                    raise ValueError("Inconsistent replay qubit mapping")
                if source_q not in mapping:
                    if emitted_q not in group["ancilla_qubits"] or emitted_q in mapping.values():
                        raise ValueError("Replay reused data or another group's ancilla")
                    mapping[source_q] = emitted_q
        if set(mapping.values()) - set(group["qubits"]) != set(expected_ancillas):
            raise ValueError("Replay does not use its complete ancilla slice")
    if ancilla_offset != batch["cost"]:
        raise ValueError("Replay ancilla allocation differs from the stored batch cost")
    _validate_replay_blocks(tested, mon, groups)
    if not mon.metadata.get(REPLAY_CHECKED_KEY):
        raise ValueError("Replay emission lacks its check metadata")
    return mon


def second_read_unitaries(plan):
    """{mid-circuit checkpoint: U_q^dagger as a 2x2 complex array} from the original circuit's reduced states."""
    rho = marginals(plan.qc, plan.emitted)
    out = {}
    for node in plan.emitted:
        r = np.asarray(rho[node], dtype=complex)
        purity = float(np.trace(r @ r).real)
        if purity < 1 - PURITY_TOL:
            raise ValueError(f"checkpoint {node} of the original circuit is not pure (purity {purity:.3e})")
        w, v = np.linalg.eigh(r)
        psi = v[:, int(np.argmax(w))]
        unitary = np.array([[psi[0], -np.conj(psi[1])], [psi[1], np.conj(psi[0])]], dtype=complex)
        out[node] = unitary.conj().T
    return out


def unitaries_payload(udag):
    """JSON form of the second-read unitaries: [real, imaginary] entries, ordered by checkpoint."""
    return [{"node": list(node), "udag": [[[float(z.real), float(z.imag)] for z in row] for row in matrix]}
            for node, matrix in sorted(udag.items())]


def check_second_read_unitaries(udag, plan, tol=1e-9):
    """Check that every U_q^dagger is unitary and maps the expected state to |0>, one per mid-circuit checkpoint."""
    rho = marginals(plan.qc, plan.emitted)
    for node, matrix in udag.items():
        m = np.asarray(matrix, dtype=complex)
        if m.shape != (2, 2) or not np.allclose(m.conj().T @ m, np.eye(2), atol=1e-9):
            raise ValueError(f"second-read unitary for {node} is not unitary")
        r = np.asarray(rho[node], dtype=complex)
        p0 = float((m @ r @ m.conj().T)[0, 0].real)
        if p0 < 1 - tol:
            raise ValueError(f"second-read unitary for {node} does not map the expected state to |0> (p0={p0:.3e})")
    if set(udag) != set(plan.emitted):
        raise ValueError("second-read unitaries differ from the mid-circuit checkpoints")


def _mid_reads(mon):
    """{instruction index: qubit} of the mid-circuit reads (a measure followed by a reset of the same qubit)."""
    data = list(mon.data)
    reads = []
    for i, ci in enumerate(data):
        if ci.operation.name != "measure":
            continue
        q = mon.find_bit(ci.qubits[0]).index
        later = next((d.operation.name for d in data[i + 1:]
                      if d.operation.name not in ("barrier", "delay", "snapshot")
                      and q in {mon.find_bit(b).index for b in d.qubits}), None)
        if later == "reset":
            reads.append((i, q))
    return dict(reads)


def add_second_reads(mon, mids, udag):
    """Insert the second read of every mid-circuit checkpoint into a batch circuit.

    After the replay block of each monitor group: apply U_q^dagger to each
    monitored qubit, measure it into a new classical register and reset it,
    reset the group's replay ancillas, and repeat the replay block.

    Returns (circuit, read labels). The labels (gate, qubit, code) follow the
    mid-circuit measurements in circuit order, with code FIRST_READ_CODE or
    SECOND_READ_CODE.
    """
    data = list(mon.data)
    reads = _mid_reads(mon)
    queues = {}
    for node in sorted(mids):
        queues.setdefault(int(node[1]), []).append(tuple(node))
    node_of_read = {}
    for i in sorted(reads):
        if not queues.get(reads[i]):
            raise ValueError(f"mid read on qubit {reads[i]} has no checkpoint node")
        node_of_read[i] = queues[reads[i]].pop(0)
    if any(queues.values()):
        raise ValueError("some checkpoint nodes have no mid read in the emitted batch")
    groups = mon.metadata[MONITOR_GROUPS_KEY]
    end_of_group = {}
    for g in groups:
        if not g["replay_data_indices"]:
            raise ValueError(f"group {g['gate_index']} has an empty replay block")
        end_of_group[max(g["replay_data_indices"])] = g
    new = mon.copy_empty_like()
    second = ClassicalRegister(len(mids), SECOND_READ_REGISTER)
    new.add_register(second)
    labels, k = [], 0
    for i, ci in enumerate(data):
        new.append(ci.operation, ci.qubits, ci.clbits)
        if i in node_of_read:
            labels.append((*node_of_read[i], FIRST_READ_CODE))
        if i in end_of_group:
            g = end_of_group[i]
            for node in sorted((g["gate_index"], int(q)) for q in g["qubits"]):
                q = node[1]
                new.append(UnitaryGate(np.asarray(udag[node], dtype=complex),
                                       label=SECOND_READ_GATE_LABEL.format(node[0], node[1])), [q])
                new.measure(q, second[k]); k += 1
                new.reset(q)
                labels.append((*node, SECOND_READ_CODE))
            for a in g["ancilla_qubits"]:
                new.reset(int(a))
            for j in g["replay_data_indices"]:
                cj = data[j]
                new.append(cj.operation, cj.qubits, cj.clbits)
    if k != len(mids):
        raise ValueError("second reads differ from the checkpoint inventory")
    new.global_phase = mon.global_phase
    new.metadata = dict(mon.metadata)
    return new, labels


def read_flag(read, count, shots, p1, alpha_read):
    """Decide one read from its number of outcomes 1.

    A second read flags on any outcome 1. A first read or final readout with a
    deterministic expected outcome flags on any contrary outcome; otherwise it
    flags when the exact two-sided binomial p-value is below `alpha_read`.
    """
    if read == "second":
        return count > 0
    if p1 < DETERMINISTIC_EPS or p1 > 1 - DETERMINISTIC_EPS:
        return (count if p1 < 0.5 else shots - count) > 0
    return bool(binomtest(count, shots, p1, alternative="two-sided").pvalue < alpha_read)


def decision(reads, changed, cone):
    """Detection and localization of one sample from its decided reads.

    The earliest flagged checkpoint, in (gate, qubit) order, gives the suspect
    gates: its backward causal cone `cone[node]`. Precision is the number of
    changed gates in the cone divided by |cone|; 1/|cone| for one changed gate.
    """
    flagged = sorted({tuple(c["node"]) for c in reads if c["flag"]})
    first = flagged[0] if flagged else None
    suspect = cone[first] if first is not None else set()
    hits = set(changed).intersection(suspect)
    return {"detected": bool(flagged), "first_flagged": list(first) if first is not None else None,
            "suspect_gates": sorted(suspect), "loc_hit": bool(hits),
            "loc_precision": len(hits) / len(suspect) if suspect else 0.0}


def multi_fault_localization(reads, gates, cone):
    """Fault coverage and localization of one sample with several changed gates.

    covered_faults  changed gates inside the cone of at least one tested checkpoint
    loc_any         the cone of the earliest flagged checkpoint contains a changed gate
    loc_all         the cones of all flagged checkpoints together contain every changed gate
    """
    faults = set(gates)
    nodes = sorted({tuple(c["node"]) for c in reads})
    scoped = sorted(gate for gate in faults
                    if any(gate in cone[node] for node in nodes))
    flagged = sorted(tuple(c["node"]) for c in reads if c["flag"])
    first = flagged[0] if flagged else None
    first_cone = set(cone[first]) if first is not None else set()
    union_cone = set()
    for node in flagged:
        union_cone.update(cone[node])
    return {"covered_faults": scoped, "loc_any": bool(flagged and faults & first_cone),
            "loc_all": bool(flagged and faults <= union_cone)}


def execute_sample(tested, plan, sample_tag, udag, *, shots=SHOTS, evolver=None):
    """Execute every batch of one CUT with both reads and decide the sample.

    Returns the sample record without its "circuit" and "sample" fields:
    status, changed gates, family size 2*K_mid + K_final, per-read threshold,
    one entry per batch (seed, width, shot-table hash), one
    entry per read (expected probability of 1, count of 1, flag) and the
    detection and localization summary. An incomplete sample has no decision
    and lists its reasons.
    """
    operations, changed = bind_replay(plan, tested)
    family = 2 * len(plan.emitted) + len(plan.lastgate)
    alpha_read = ALPHA / family
    output = {"status": "complete", "changed_gates": changed, "family_size": family,
              "alpha_read": alpha_read, "batches": [], "reads": []}
    errors = []
    for batch_id, batch in enumerate(plan.batches):
        mids = [nd for nd in plan.emitted if nd[0] in batch["nodes"]]
        final_nodes = list(plan.lastgate) if batch_id == 0 else []
        try:
            mon = build_batch(tested, plan, operations, batch_id)
            circuit, labels = add_second_reads(mon, mids, udag)
            seed = _seed32(plan.key, sample_tag, *BATCH_SEED_LABELS, batch_id)
            result = sample_joint_trajectory_dfs(circuit, event_labels=labels, final_nodes=final_nodes,
                                                 shots=shots, seed=seed, evolver=evolver)
            output["batches"].append({"batch": batch_id, "seed": seed, "qubits": circuit.num_qubits,
                                      "shot_table_sha256": result["shot_table_sha256"]})
            if not result["complete"]:
                errors.extend(result["reasons"])
                continue
            for read in result["event_order"]:
                node = tuple(read[:2])
                name = READ_NAMES[read[2]] if len(read) == 3 else "final"
                p1 = 0.0 if name == "second" else plan.p1e[node]
                count = int(result["counts"][read])
                output["reads"].append({
                    "node": list(node), "read": name, "batch": batch_id, "p1_expected": p1,
                    "count1": count, "shots": shots,
                    "flag": bool(read_flag(name, count, shots, p1, alpha_read)),
                })
        except Exception as exc:
            errors.append(f"batch-{batch_id}:{type(exc).__name__}:{exc}")
    expected_reads = sorted(list(plan.emitted) * 2 + list(plan.lastgate))
    observed = sorted(tuple(c["node"]) for c in output["reads"])
    if errors or observed != expected_reads:
        output.update(status="incomplete", reasons=errors, detected=None, first_flagged=None,
                      suspect_gates=[], loc_hit=None, loc_precision=None)
        return output
    output.update(decision(output["reads"], changed, plan.cone))
    return output
