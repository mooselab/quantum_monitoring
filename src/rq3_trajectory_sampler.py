"""Sample the joint measurement outcomes of a QMon batch circuit, shot by shot.

The circuit is cut into unitary segments, mid-circuit reads (a measurement
followed by a reset of the same qubit), resets of other qubits and final
measurements. The state is evolved segment by segment. At a read, every
shot draws its outcome from the probability of measuring 1. If the read
qubit is in a product state with the rest (determinant residual at most
SEP_TOL), all shots continue from one state. Otherwise the shots split by
outcome, and each group continues from its own post-measurement state.
Final measurements are drawn jointly for each group.

Each random generator is keyed by the batch seed, the index of the read and
the outcomes at the earlier splits of the group.
"""
import hashlib

import numpy as np
from qiskit import QuantumCircuit

import rq3_realexec_eval
from rq3_realexec_eval import BRANCH_STATE_NORM_EPS, SEP_TOL, SHOTS, _aer_evolve

# Literal hashed into every random generator key of the stored records.
SAMPLER_ID = "dfs-path-seeded-v1"
RESET_RANK_TOL = 1e-9


class StateEvolver:
    """State-vector operations of the sampler.

    Unitary segments run on the evolver's Qiskit Aer simulator through
    rq3_realexec_eval._aer_evolve, which reads it from rq3_realexec_eval._SEG_SIM.
    """

    def __init__(self, threads=1):
        from qiskit_aer import AerSimulator
        self.simulator = AerSimulator(method="statevector", max_parallel_threads=int(threads))

    def zero_state(self, n):
        state = np.zeros(2 ** n, dtype=complex)
        state[0] = 1.0
        return state

    def evolve(self, state, segment):
        rq3_realexec_eval._SEG_SIM = self.simulator
        return _aer_evolve(np.asarray(state), segment)

    def split(self, state, n, axis):
        """Project one qubit on 0 and on 1.

        Returns (state0, state1, p0, p1, residual). `axis` is the qubit's axis
        in the (2,)*n tensor; the residual is p0*p1 - |<state0|state1>|^2.
        """
        view = state.reshape(2 ** axis, 2, 2 ** (n - 1 - axis))
        state0 = np.ascontiguousarray(view[:, 0, :]).reshape(-1)
        state1 = np.ascontiguousarray(view[:, 1, :]).reshape(-1)
        p0 = float(np.vdot(state0, state0).real)
        p1 = min(max(float(np.vdot(state1, state1).real), 0.0), 1.0)
        residual = p0 * p1 - abs(complex(np.vdot(state0, state1))) ** 2
        return state0, state1, p0, p1, float(residual)

    def reset_embedding(self, substate, n, axis):
        """Normalized full state with the measured qubit in |0>, or None for a zero-norm branch."""
        norm = float(np.linalg.norm(substate))
        if norm < BRANCH_STATE_NORM_EPS:
            return None
        output = np.zeros((2 ** axis, 2, 2 ** (n - 1 - axis)), dtype=complex)
        output[:, 0, :] = (substate / norm).reshape(2 ** axis, 2 ** (n - 1 - axis))
        return output.reshape(-1)

    def trace_reset(self, state, n, qubits, tol):
        """Reset `qubits` to |0> when they are in a product state with the rest.

        Returns (new state, residual); the state is None when the squared
        distance to a product state exceeds `tol`.
        """
        axes = [n - 1 - int(q) for q in qubits]
        kept_axes = [a for a in range(n) if a not in axes]
        array = np.moveaxis(state.reshape((2,) * n), kept_axes + axes, list(range(n)))
        m = array.reshape(2 ** len(kept_axes), 2 ** len(axes))
        norms = np.linalg.norm(m, axis=0)
        column = int(np.argmax(norms))
        top = float(norms[column])
        if top <= 0:
            return None, float("inf")
        u = m[:, column] / top
        residual = float(np.linalg.norm(m - np.outer(u, u.conj() @ m)) ** 2)
        if residual > tol:
            return None, residual
        new = np.zeros((2 ** len(kept_axes), 2 ** len(axes)), dtype=complex)
        new[:, 0] = u
        new = np.moveaxis(new.reshape((2,) * n), list(range(n)), kept_axes + axes).reshape(-1)
        return new, residual

    def joint_qubit_probabilities(self, state, n, qubits):
        """Joint computational-basis distribution of `qubits`, first qubit most significant."""
        qubits = list(qubits)
        if not qubits:
            return np.array([1.0])
        axes = [n - 1 - int(qubit) for qubit in qubits]
        if len(axes) != len(set(axes)):
            raise ValueError(f"final joint sample contains duplicate qubits: {qubits}")
        array = (np.abs(state) ** 2).reshape((2,) * n)
        keep = sorted(axes)
        drop = tuple(axis for axis in range(n) if axis not in set(axes))
        marginal = array.sum(axis=drop) if drop else array
        permutation = [keep.index(axis) for axis in axes]
        if len(permutation) > 1:
            marginal = np.transpose(marginal, axes=permutation)
        flat = np.clip(np.asarray(marginal).reshape(-1), 0.0, None)
        total = float(flat.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("invalid final joint probability distribution")
        return flat / total


def _label(node):
    """Text form of a read label: its parts joined by ':'."""
    return ":".join(str(part) for part in node)


def measurement_plan(mon):
    """Cut a batch circuit into the steps of the sampler.

    Returns (plan, read_qubits, reasons). `plan` lists ("segment", circuit),
    ("mid", qubit) and ("reset", qubits) steps in circuit order; consecutive
    resets of qubits that were not just measured form one step. `read_qubits`
    lists the qubits of the mid-circuit reads in circuit order. `reasons`
    names what the sampler cannot execute.
    """
    data = list(mon.data)
    mid, consumed, finals = {}, set(), []
    for index, ci in enumerate(data):
        if ci.operation.name != "measure":
            continue
        qubit = mon.find_bit(ci.qubits[0]).index
        nxt = None
        for later in range(index + 1, len(data)):
            cand = data[later]
            if cand.operation.name in ("barrier", "delay", "snapshot"):
                continue
            if any(mon.find_bit(b).index == qubit for b in cand.qubits):
                nxt = (later, cand.operation.name)
                break
        if nxt and nxt[1] == "reset":
            mid[index] = qubit
            consumed.add(nxt[0])
        else:
            finals.append(index)
    reasons = []
    if finals:
        for index in range(min(finals) + 1, len(data)):
            if data[index].operation.name not in ("measure", "barrier", "delay", "snapshot"):
                reasons.append("nonterminal-final-measurement")
                break
    plan, segment, pending_resets = [], QuantumCircuit(mon.num_qubits), []

    def flush_segment():
        nonlocal segment
        if segment.data:
            plan.append(("segment", segment))
            segment = QuantumCircuit(mon.num_qubits)

    def flush_resets():
        nonlocal pending_resets
        if pending_resets:
            plan.append(("reset", tuple(pending_resets)))
            pending_resets = []

    for index, ci in enumerate(data):
        name = ci.operation.name
        if name in ("barrier", "delay", "snapshot"):
            continue
        if name == "measure":
            if index in mid:
                flush_segment(); flush_resets()
                plan.append(("mid", mid[index]))
            continue
        if name == "reset":
            if index in consumed:
                continue
            flush_segment()
            pending_resets.append(mon.find_bit(ci.qubits[0]).index)
            continue
        if getattr(ci.operation, "condition", None) is not None:
            reasons.append(f"conditional-operation:{index}")
            continue
        flush_resets()
        segment.append(ci.operation, [mon.find_bit(b).index for b in ci.qubits])
    flush_segment(); flush_resets()
    return plan, [mid[i] for i in sorted(mid)], sorted(set(reasons))


def _path_rng(seed, event_index, path, depth, purpose="mid"):
    digest = hashlib.sha256(f"{SAMPLER_ID}|{int(seed)}|{purpose}|{int(event_index)}|{depth}|{path}".encode("ascii"))
    return np.random.default_rng(int.from_bytes(digest.digest()[:8], "big"))


def sample_joint_trajectory_dfs(mon, *, event_labels, final_nodes=(), shots=SHOTS, seed=0, evolver=None):
    """Sample `shots` joint outcomes of every read of a batch circuit.

    `event_labels` gives one label per mid-circuit read in circuit order; its
    second entry is the read qubit. `final_nodes` are (gate, qubit) labels of
    the final measurements to record.

    Returns {"complete", "reasons", "shots", "shot_table", "counts",
    "event_order", "shot_table_sha256"}. `shot_table` maps each label to its
    0/1 outcomes per shot and `counts` to its number of outcomes 1. The hash
    covers the labels and packed outcome bits in `event_order`. When the
    circuit cannot be sampled, `complete` is false and `reasons` says why.
    """
    ev = evolver if evolver is not None else StateEvolver()
    shots = int(shots)
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    final_nodes = [tuple(node) for node in final_nodes]
    plan, event_qubits, reasons = measurement_plan(mon)

    event_nodes = [tuple(lab) for lab in event_labels]
    if len(event_nodes) != len(event_qubits):
        reasons.append(f"event-label-count:{len(event_nodes)}!={len(event_qubits)}")
    for lab, qubit in zip(event_nodes, event_qubits):
        if int(lab[1]) != qubit:
            reasons.append(f"event-label-qubit:{_label(lab)}!=q{qubit}")

    columns = {node: np.zeros(shots, dtype=np.uint8) for node in event_nodes + final_nodes}
    reasons = list(dict.fromkeys(reasons))
    event_order = event_nodes + final_nodes

    def finish(complete):
        table_hash, counts = None, {}
        if complete:
            digest = hashlib.sha256()
            for node in event_order:
                digest.update(_label(node).encode("ascii"))
                digest.update(np.packbits(columns[node]).tobytes())
                counts[node] = int(columns[node].sum())
            table_hash = digest.hexdigest()
        return {"complete": complete, "reasons": list(dict.fromkeys(reasons)), "shots": shots,
                "shot_table": columns, "counts": counts, "event_order": event_order,
                "shot_table_sha256": table_hash}

    if reasons:
        return finish(False)

    n = mon.num_qubits
    final_qubits = []
    for node in final_nodes:
        if int(node[1]) not in final_qubits:
            final_qubits.append(int(node[1]))
    by_qubit = {qubit: np.zeros(shots, dtype=np.uint8) for qubit in final_qubits}
    initial = ev.zero_state(n)
    # stack items: (shot indices, state, next step, read offset, outcomes at earlier splits, number of splits)
    stack = [(np.arange(shots, dtype=np.int32), initial, 0, 0, "", 0)]

    while stack:
        indices, state, step, offset, path, depth = stack.pop()
        split = False
        while step < len(plan):
            kind, payload = plan[step]
            step += 1
            if kind == "reset":
                state, residual = ev.trace_reset(state, n, payload, RESET_RANK_TOL)
                if state is None:
                    reasons.append(f"reset-entangled:{','.join(map(str, payload))}:{residual:.2e}")
                    return finish(False)
                continue
            if kind == "segment":
                try:
                    state = ev.evolve(state, payload)
                except Exception as exc:
                    reasons.append(f"segment-error:{type(exc).__name__}:{str(exc)[:160]}")
                    return finish(False)
                continue
            qubit = int(payload)
            node = event_nodes[offset]
            event_index = offset
            offset += 1
            axis = n - 1 - qubit
            state0, state1, p0, p1, residual = ev.split(state, n, axis)
            rng = _path_rng(seed, event_index, path, depth)
            outcomes = (rng.random(len(indices)) < p1).astype(np.uint8)
            columns[node][indices] = outcomes
            if residual <= SEP_TOL:
                representative = state0 if p0 >= p1 else state1
                state = ev.reset_embedding(representative, n, axis)
                if state is None:
                    reasons.append(f"reset-embedding-failure:{_label(node)}")
                    return finish(False)
                continue
            for outcome, substate in ((1, state1), (0, state0)):
                selected = indices[outcomes == outcome]
                if not len(selected):
                    continue
                embedded = ev.reset_embedding(substate, n, axis)
                if embedded is None:
                    reasons.append(f"branch-embedding-failure:{_label(node)}:{outcome}")
                    return finish(False)
                stack.append((selected, embedded, step, offset, path + str(outcome), depth + 1))
            split = True
            break
        if split:
            continue
        if final_qubits:
            try:
                probabilities = ev.joint_qubit_probabilities(state, n, final_qubits)
                rng = _path_rng(seed, len(event_qubits), path, depth, purpose="final")
                drawn = rng.choice(len(probabilities), size=len(indices), p=probabilities)
                width = len(final_qubits)
                for position, qubit in enumerate(final_qubits):
                    by_qubit[qubit][indices] = ((drawn >> (width - 1 - position)) & 1).astype(np.uint8)
            except Exception as exc:
                reasons.append(f"final-sample-error:{type(exc).__name__}:{str(exc)[:160]}")
                return finish(False)
    for node in final_nodes:
        columns[node] = by_qubit[int(node[1])]
    return finish(True)
