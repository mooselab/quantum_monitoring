"""Statistical, projection and dynamic-ancilla assertions at QMon's deployed checkpoints and batches.

``run`` executes one circuit, ``merge`` joins the record files of all circuits,
``tables`` computes the result tables from the records.
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from scipy.stats import binomtest, chisquare

from baseline_liu import classical_assertion, superposition_assertion
from circuits_selection import standard_final_read_nodes
from mps_analysis import causal_cone
from rq3_eval import marginals, monitored_nodes
from rq3_manifest import apply_manifest_slot, circuit_qasm_sha256, stable_hash
from rq3_realexec_eval import ALPHA, DETERMINISTIC_EPS, SHOTS, _seed32

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "inputs" / "rq3_detection_dataset.json.gz"
RESULTS = ROOT / "results" / "rq3_matched_batch"
METHODS = ("statistical", "projection", "dynamic_ancilla")
LABELS = {"qmon": "QMon", "statistical": "Statistical assertion",
          "projection": "Projection assertion", "dynamic_ancilla": "Dynamic ancilla"}
QMAX = 24
SEED_LABEL = "matched-batch"


def save_json(path, value):
    """Write a JSON file with sorted keys through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_records(path, records):
    """Write records as gzip-compressed JSON lines with sorted keys, through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(temporary, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for record in records:
                line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.write(line.encode() + b"\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_records(path):
    """Yield the records of a gzip-compressed JSON-lines file."""
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def read_dataset(path=DATASET):
    """Read the detection dataset: the stored QMon plan and the mutants of every circuit."""
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def checked_plan(plan):
    """Check the checksum, batch numbering, batch membership and Qmax of a stored QMon plan and return it."""
    body = dict(plan)
    digest = body.pop("plan_sha256")
    if stable_hash(body) != digest:
        raise ValueError("Stored QMon plan checksum mismatch")
    if plan["qmax"] != QMAX:
        raise ValueError("Stored QMon plan does not have Qmax=24")
    batches = plan["batches"]
    if not batches or [b["batch"] for b in batches] != list(range(len(batches))):
        raise ValueError("Invalid batch numbering")
    gates = [g for b in batches for g in b["nodes"]]
    groups = [g["gate_index"] for g in plan["monitor_groups"]]
    if len(gates) != len(set(gates)) or set(gates) != set(groups):
        raise ValueError("Batch membership does not match deployed groups")
    if set(gates) & set(plan["infeasible_nodes"]):
        raise ValueError("An excluded gate appears in a deployed batch")
    if any(plan["original_qubits"] + b["cost"] > QMAX for b in batches):
        raise ValueError("Stored QMon batch exceeds Qmax")
    return plan


class MatchedPlan:
    """Deployed checkpoints of a stored QMon plan, by batch, and their expected states.

    ``batches`` lists the (gate, qubit) checkpoints of each batch; eligible final
    readouts are in batch 0. ``p1`` and ``amplitudes`` give the expected
    probability of outcome 1 and the expected pure state of each checkpoint
    in the original circuit.
    """

    def __init__(self, qc, saved):
        self.qc = qc
        self.saved = checked_plan(saved)
        if circuit_qasm_sha256(qc) != saved["source_qasm_sha256"]:
            raise ValueError("Original circuit differs from the stored plan")
        candidates = sorted(monitored_nodes(qc))
        final = sorted(standard_final_read_nodes(qc, candidates))
        groups = {
            g["gate_index"]: [(g["gate_index"], q) for q in g["qubits"]]
            for g in saved["monitor_groups"]
        }
        self.batches = [
            sorted([nd for g in b["nodes"] for nd in groups[g]]
                   + (final if b["batch"] == 0 else []))
            for b in saved["batches"]
        ]
        self.nodes = sorted(nd for batch in self.batches for nd in batch)
        if (len(set(self.nodes)) != len(self.nodes)
                or len(self.nodes) != saved["deployed_checkpoint_count"]
                or len(final) != saved["deployed_final_read_count"]
                or len(candidates) != saved["all_monitorable_checkpoint_count"]
                or not set(self.nodes) <= set(candidates)):
            raise ValueError("Reconstructed checkpoint set differs from the stored plan")
        excluded = set(map(tuple, saved["individually_infeasible_checkpoint_nodes"]))
        if excluded & set(self.nodes):
            raise ValueError("Excluded checkpoint included in the comparison")
        rho = marginals(qc, self.nodes)
        self.p1 = {nd: float(np.clip(rho[nd][1, 1].real, 0, 1)) for nd in self.nodes}
        self.amplitudes = {}
        for nd in self.nodes:
            eigenvalues, vectors = np.linalg.eigh(rho[nd])
            if eigenvalues[-1] < 1 - 1e-9:
                raise ValueError(f"Reference checkpoint is not pure: {nd}")
            self.amplitudes[nd] = vectors[:, -1]
        self.templates = {method: {} for method in METHODS[1:]}

    def template(self, method, node):
        """Return the assertion circuit of a projection or dynamic-ancilla assertion at one checkpoint."""
        if node not in self.templates[method]:
            self.templates[method][node] = assertion_template(
                method, self.amplitudes[node], self.p1[node])
        return self.templates[method][node]


def assertion_template(method, amplitudes, expected_p1):
    """Build the circuit that asserts a one-qubit pure state.

    A projection assertion uses one qubit and one bit. A dynamic-ancilla
    assertion uses the data qubit, one ancilla that is reset after its
    measurement, and one bit. Outcome 1 is an assertion failure.
    """
    if method == "projection":
        from pytket.circuit import Circuit, ProjectorAssertionBox
        from pytket.extensions.qiskit import AerBackend, tk_to_qiskit
        projector = np.outer(amplitudes, np.conjugate(amplitudes))
        tkc = Circuit(1)
        tkc.add_assertion(ProjectorAssertionBox(projector), [0], name="checkpoint")
        compiled = AerBackend().get_compiled_circuit(tkc, optimisation_level=0)
        if (len(compiled.bits) != 1
                or compiled.bits[0].reg_name != "tk_DEBUG_ZERO_REG_checkpoint"):
            raise ValueError("Projection assertion bit is not tk_DEBUG_ZERO_REG_checkpoint")
        template = tk_to_qiskit(compiled)
        if template.num_qubits != 1 or template.num_clbits != 1:
            raise ValueError("Projection assertion circuit is not one qubit and one bit")
        return template
    if method != "dynamic_ancilla":
        raise ValueError(f"Unknown method: {method}")
    template = QuantumCircuit(1)
    q = template.qubits[0]
    if expected_p1 < DETERMINISTIC_EPS or expected_p1 > 1 - DETERMINISTIC_EPS:
        ok = classical_assertion(template, [q], int(expected_p1 > 0.5))
    else:
        a0, a1 = amplitudes
        theta = 2 * float(np.arctan2(abs(a1), abs(a0)))
        phi = float(np.angle(a1) - np.angle(a0))
        ok = superposition_assertion(template, [q], {q: (theta, phi)}, 1)
    if not ok or template.num_qubits != 2 or template.num_clbits != 1:
        raise ValueError("Dynamic-ancilla assertion circuit is not two qubits and one bit")
    template.reset(1)
    return template


def build_batch(circuit, plan, method, batch_id):
    """Insert the assertions of one batch into a circuit, each after its gate."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    nodes = plan.batches[batch_id]
    extra = int(method == "dynamic_ancilla" and bool(nodes))
    output = QuantumCircuit(circuit.num_qubits + extra, len(nodes))
    output.global_phase = circuit.global_phase
    if output.num_qubits > QMAX:
        raise ValueError("Batch circuit exceeds Qmax")
    at_gate = {}
    for bit, node in enumerate(nodes):
        at_gate.setdefault(node[0], []).append((bit, node))
    measured = set()
    for index, instruction in enumerate(circuit.data):
        name = instruction.operation.name
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        if name == "measure":
            measured.update(qubits)
            continue
        if name in ("barrier", "delay", "snapshot"):
            continue
        if (name == "reset" or instruction.clbits
                or getattr(instruction.operation, "condition", None) is not None
                or measured.intersection(qubits)):
            raise ValueError("Source circuit has a reset, a classical condition or a gate after a measurement")
        output.append(instruction.operation, qubits)
        for bit, node in at_gate.get(index, []):
            if method == "statistical":
                output.measure(node[1], bit)
            else:
                mapping = [node[1]] + ([circuit.num_qubits] if extra else [])
                output.compose(plan.template(method, node), qubits=mapping,
                               clbits=[bit], inplace=True)
    if output.count_ops().get("measure", 0) != len(nodes):
        raise ValueError("Not every checkpoint was instrumented exactly once")
    return output


def statistical_flag(count1, expected_p1, family_size, shots=SHOTS):
    """Decide a statistical assertion from the number of shots with outcome 1.

    A deterministic expectation flags any other outcome. Otherwise the
    chi-square test (exact binomial test when an expected count is below 5)
    flags when its p-value is below ALPHA / family_size.
    """
    if not 0 <= count1 <= shots or family_size <= 0:
        raise ValueError("count1 must be in [0, shots] and family_size positive")
    if expected_p1 < DETERMINISTIC_EPS:
        return count1 > 0
    if expected_p1 > 1 - DETERMINISTIC_EPS:
        return count1 < shots
    expected = np.array([1 - expected_p1, expected_p1]) * shots
    if expected.min() >= 5:
        pvalue = chisquare([shots - count1, count1], expected).pvalue
    else:
        pvalue = binomtest(count1, shots, expected_p1, alternative="two-sided").pvalue
    return bool(pvalue < ALPHA / family_size)


def checkpoint_counts(counts, width, shots):
    """Return the number of shots with outcome 1 for each of ``width`` bits, bit 0 first."""
    if sum(counts.values()) != shots:
        raise ValueError("Simulator did not return all shots")
    totals = [0] * width
    for key, multiplicity in counts.items():
        bits = key.replace(" ", "")
        if len(bits) != width or set(bits) - {"0", "1"}:
            raise ValueError("Simulator bit string does not have one binary digit per checkpoint")
        for index, bit in enumerate(reversed(bits)):
            if bit == "1":
                totals[index] += int(multiplicity)
    return totals


def run_method(circuit, plan, method, sample_tag, backend, shots=SHOTS):
    """Execute every batch of one method on a circuit; return counts, seeds and flagged checkpoints."""
    batches = []
    flagged = []
    extra_qubits = []
    for batch_id, nodes in enumerate(plan.batches):
        qc = build_batch(circuit, plan, method, batch_id)
        compiled = transpile(qc, backend, optimization_level=0)
        seed = _seed32(plan.saved["circuit"], sample_tag, SEED_LABEL, method, batch_id)
        result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
        if not result.success:
            raise RuntimeError(str(result.status))
        counts = checkpoint_counts(result.get_counts(), len(nodes), shots)
        for nd, count1 in zip(nodes, counts):
            flag = (statistical_flag(count1, plan.p1[nd], len(plan.nodes), shots)
                    if method == "statistical" else count1 > 0)
            if flag:
                flagged.append(nd)
        batches.append({"batch": batch_id, "count1": counts, "seed": seed})
        extra_qubits.append(qc.num_qubits - circuit.num_qubits)
    return {
        "detected": bool(flagged),
        "flagged_nodes": [list(nd) for nd in sorted(flagged)],
        "peak_extra_qubits": max(extra_qubits),
        "batches": batches,
    }


def localization(qc, flagged_nodes, changed_gate):
    """Return the first flagged checkpoint and the localization precision of its backward causal cone."""
    if not flagged_nodes:
        return {"first_flagged": None, "loc_hit": False, "loc_precision": 0.0}
    first = flagged_nodes[0]
    cone = causal_cone(qc, first[0], first[1])[0]
    hit = changed_gate in cone
    return {"first_flagged": first, "loc_hit": hit,
            "loc_precision": 1.0 / len(cone) if hit else 0.0}


def run_circuit(dataset, key, output, shots=SHOTS):
    """Execute the three methods on the original circuit and on every mutant that is not output-equivalent.

    Writes one record per sample to ``output`` and returns the records.
    """
    if key not in dataset["circuits"]:
        raise ValueError(f"Unknown circuit: {key}")
    entry = dataset["circuits"][key]
    qc = QuantumCircuit.from_qasm_file(str(ROOT / "quantum_circuits" / key))
    plan = MatchedPlan(qc, entry["plan"])
    backend = AerSimulator(method="statevector", max_parallel_threads=1,
                           max_parallel_shots=1, max_memory_mb=4096,
                           shot_branching_enable=True)
    samples = [("correct", None)] + [
        (m["slot"]["slot_id"], m) for m in entry["mutants"]
        if not m["slot"]["output_equivalent"]
    ]
    records = []
    for tag, mutant in samples:
        circuit = qc if mutant is None else apply_manifest_slot(qc, mutant["slot"])
        changed_gate = None if mutant is None else mutant["slot"]["gate"]
        record = {
            "circuit": key, "sample": tag, "shots": shots,
            "mutation_seed": None if mutant is None else mutant["slot"]["seed"],
            "changed_gate": changed_gate,
            "candidate_covered": None if mutant is None else mutant["candidate_covered"],
            "checkpoints": [[list(nd) for nd in batch] for batch in plan.batches],
            "methods": {},
        }
        for method in METHODS:
            result = run_method(circuit, plan, method, tag, backend, shots)
            result.update(localization(qc, result["flagged_nodes"], changed_gate))
            record["methods"][method] = result
            print(f"{key} {tag} {method} detected={result['detected']}", flush=True)
        records.append(record)
    save_records(output, records)
    return records


def merge(dataset, directory, output):
    """Join the record files of all circuits of the dataset into one file, ordered by circuit name."""
    def records():
        for key in sorted(dataset["circuits"]):
            yield from read_records(Path(directory) / (key + ".jsonl.gz"))
    save_records(output, records())


def count_summary(values):
    """Mean, median, nearest-rank 75th percentile and maximum of a list of counts."""
    values = sorted(values)
    if not values:
        return None
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p75_nearest_rank": values[math.ceil(.75 * len(values)) - 1],
            "maximum": values[-1]}


def seed_summary(by_seed, key):
    """Mean and sample standard deviation of one value over the per-seed entries."""
    values = [s[key] for s in by_seed]
    return {"seed_mean": float(np.mean(values)) if values else None,
            "seed_sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def aggregate(dataset, records):
    """Compute detection, localization precision, false alarms, misses, planned runs and extra qubits."""
    records = list(records)
    expected = {(name, "correct") for name in dataset["circuits"]} | {
        (name, mutant["slot"]["slot_id"]) for name, entry in dataset["circuits"].items()
        for mutant in entry["mutants"] if not mutant["slot"]["output_equivalent"]}
    samples = [(record["circuit"], record["sample"]) for record in records]
    if len(samples) != len(expected) or set(samples) != expected:
        raise ValueError("Records are not the correct circuits and the non-output-equivalent mutants of the dataset, each once")
    correct, mutants = [], []
    for record in records:
        (correct if record["sample"] == "correct" else mutants).append(record)
    covered = [r for r in mutants if r["candidate_covered"]]
    summaries = {}
    for method in METHODS:
        def flag(record):
            return record["methods"][method]["detected"]
        rates = {}
        for scope, population in (("all", mutants), ("candidate_covered", covered)):
            by_seed = []
            for seed in range(1, 6):
                group = [r for r in population if r["mutation_seed"] == seed]
                if group:
                    by_seed.append({"seed": seed, "detected": sum(flag(r) for r in group),
                                    "n": len(group), "rate": sum(flag(r) for r in group) / len(group)})
            rates[scope] = {"n": len(population),
                            "detected": sum(flag(r) for r in population), "by_seed": by_seed,
                            **seed_summary(by_seed, "rate")}
        by_seed = []
        for seed in range(1, 6):
            values = [r["methods"][method]["loc_precision"] for r in mutants
                      if r["mutation_seed"] == seed and flag(r)]
            if values:
                by_seed.append({"seed": seed, "n": len(values), "mean": float(np.mean(values))})
        rates["localization_precision"] = {"n": rates["all"]["detected"], "by_seed": by_seed,
                                           **seed_summary(by_seed, "mean")}
        rates["false_alarms"] = {"flagged": sum(flag(r) for r in correct), "n": len(correct)}
        rates["misses"] = {scope: rates[scope]["n"] - rates[scope]["detected"]
                           for scope in ("all", "candidate_covered")}
        summaries[method] = rates
    plans = [e["plan"] for e in dataset["circuits"].values()]
    batches = [len(p["batches"]) for p in plans]
    candidates = [p["all_monitorable_checkpoint_count"] for p in plans]
    extra_qubits = {"qmon": count_summary([max(b["cost"] for b in p["batches"]) for p in plans])}
    for method in METHODS:
        extra_qubits[method] = count_summary(
            [r["methods"][method]["peak_extra_qubits"] for r in correct])
    return {
        "shots_per_run": SHOTS, "circuits": len(plans), "correct_circuits": len(correct),
        "mutants": len(mutants), "candidate_covered_mutants": len(covered),
        "methods": summaries,
        "planned_runs": {
            "first_comparison": {"qmon": count_summary(batches),
                                 "assertions": count_summary(candidates)},
            "second_comparison": count_summary(batches),
            "single_batch_plans": sum(b == 1 for b in batches),
            "first_comparison_ratio_of_means": float(np.mean(candidates) / np.mean(batches)),
        },
        "test_shots_second_comparison": count_summary([SHOTS * b for b in batches]),
        "extra_qubits": extra_qubits,
    }


def format_tables(result):
    """Format the result of ``aggregate`` as text tables."""
    def rate(entry):
        return (f"{100 * entry['seed_mean']:.1f} +/- {100 * entry['seed_sample_sd']:.1f}% "
                f"({entry['detected']:,}/{entry['n']:,})")

    def runs(entry):
        return f"{entry['median']:.0f} / {entry['p75_nearest_rank']} / {entry['mean']:.1f}"

    def batched(method):
        return "Batched " + method.replace("_", " ")

    lines = [
        "Assertions at identical deployed checkpoints and batches",
        f"{result['mutants']:,} mutants, {result['candidate_covered_mutants']:,} candidate-covered, "
        f"{result['correct_circuits']} correct circuits, {result['shots_per_run']:,} shots per batch.",
        "Rates and localization precision: mean +/- sample standard deviation over the five mutation seeds.",
        "",
        f"{'Configuration':32}{'Detection':32}{'Candidate-covered detection':32}"
        f"{'Localization precision':30}False alarms",
    ]
    for method in METHODS:
        m = result["methods"][method]
        loc, alarms = m["localization_precision"], m["false_alarms"]
        precision = f"{loc['seed_mean']:.3f} +/- {loc['seed_sample_sd']:.3f} (n={loc['n']:,})"
        lines.append(
            f"{batched(method):32}{rate(m['all']):32}"
            f"{rate(m['candidate_covered']):32}{precision:30}"
            f"{100 * alarms['flagged'] / alarms['n']:.1f}% ({alarms['flagged']}/{alarms['n']})")
    lines += ["", f"{'Configuration':32}{'Missed mutants':32}Missed candidate-covered mutants"]
    for method in METHODS:
        m = result["methods"][method]
        missed = f"{m['misses']['all']:,} of {m['all']['n']:,}"
        lines.append(
            f"{batched(method):32}{missed:32}"
            f"{m['misses']['candidate_covered']:,} of {m['candidate_covered']['n']:,}")
    planned, extra = result["planned_runs"], result["extra_qubits"]
    first = planned["first_comparison"]
    lines += [
        "",
        f"Planned runs and extra qubits on {result['circuits']} circuits, "
        f"{result['shots_per_run']:,} shots per run",
        f"{'Method':24}{'Runs, first comparison':28}{'Runs, second comparison':28}Extra qubits",
        f"{'':24}{'median / P75 / mean':28}{'median / P75 / mean':28}median / P75 / maximum",
    ]
    for method in ("qmon",) + METHODS:
        e = extra[method]
        lines.append(
            f"{LABELS[method]:24}{runs(first['qmon' if method == 'qmon' else 'assertions']):28}"
            f"{runs(planned['second_comparison']):28}"
            f"{e['median']:.0f} / {e['p75_nearest_rank']} / {e['maximum']}")
    single, shots = planned["single_batch_plans"], result["test_shots_second_comparison"]
    lines += [
        "",
        f"QMon plans with a single batch: {single} of {result['circuits']} "
        f"({100 * single / result['circuits']:.1f}%)",
        "Ratio of mean planned runs in the first comparison, assertions to QMon: "
        f"{planned['first_comparison_ratio_of_means']:.2f} "
        f"({first['assertions']['mean']:.1f}/{first['qmon']['mean']:.1f})",
        f"Test shots per circuit in the second comparison: median {shots['median']:,.0f}, "
        f"P75 {shots['p75_nearest_rank']:,}",
    ]
    return "\n".join(lines) + "\n"


def write_tables(dataset, records, directory):
    """Write tables.json and tables.txt for the records and return the text."""
    result = aggregate(dataset, read_records(records))
    text = format_tables(result)
    save_json(Path(directory) / "tables.json", result)
    Path(directory, "tables.txt").write_text(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET, help="detection dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute one circuit and write <circuit>.jsonl.gz")
    run.add_argument("--circuit", required=True, help="file name in quantum_circuits/")
    run.add_argument("--output-dir", type=Path, required=True, help="directory of the record file")
    join = commands.add_parser("merge", help="join the record files of all circuits")
    join.add_argument("--input-dir", type=Path, required=True,
                      help="directory with <circuit>.jsonl.gz of every circuit")
    join.add_argument("--output", type=Path, default=RESULTS / "records.jsonl.gz", help="joined record file")
    tables = commands.add_parser("tables", help="write tables.json and tables.txt")
    tables.add_argument("--records", type=Path, default=RESULTS / "records.jsonl.gz", help="joined record file")
    tables.add_argument("--output-dir", type=Path, default=RESULTS, help="directory of the two table files")
    args = parser.parse_args()
    dataset = read_dataset(args.dataset)
    if args.command == "run":
        run_circuit(dataset, args.circuit, args.output_dir / (args.circuit + ".jsonl.gz"))
    elif args.command == "merge":
        merge(dataset, args.input_dir, args.output)
    else:
        print(write_tables(dataset, args.records, args.output_dir), end="")


if __name__ == "__main__":
    main()
