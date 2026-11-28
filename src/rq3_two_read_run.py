"""Run QMon with first and second reads on one circuit of the single- or multi-fault population.

  python src/rq3_two_read_run.py run --population single|multi --circuit NAME --output FILE [--threads N]
  python src/rq3_two_read_run.py check FILE [FILE ...]

`run` executes the correct circuit and every mutant (single) or variant
(multi) of the circuit and writes one JSON object per sample to a gzip file.
`check` recomputes the seeds, expected probabilities, flags and decisions of
record files from the original circuits and the stored counts and compares
them with the stored values.
"""
import argparse
import functools
import gzip
import json
import os
from pathlib import Path

from qiskit import QuantumCircuit

from mps_analysis import causal_cone
from rq3_eval import marginals
from rq3_manifest import apply_manifest_slot, apply_manifest_slots, file_sha256
from rq3_realexec_eval import ALPHA, SHOTS, _seed32
from rq3_trajectory_sampler import StateEvolver
from rq3_two_read_checkpoint import (
    BATCH_SEED_LABELS, CheckpointPlan, check_second_read_unitaries, decision, execute_sample,
    multi_fault_localization, read_flag, second_read_unitaries, validate_layout,
)

ROOT = Path(__file__).resolve().parents[1]
CIRCUIT_DIR = ROOT / "quantum_circuits"
DATASET = ROOT / "inputs" / "rq3_detection_dataset.json.gz"
MULTI_DATASET = ROOT / "inputs" / "rq3_multi_fault_dataset.json.gz"
# Sample tags that enter the batch seeds of the stored records.
CORRECT_TAG = "false-alarm-1"
MUTANT_TAG = "mutant-{slot}"
VARIANT_TAG = "s{seed}m{faults}g{gates}"
# Largest accepted difference between a stored and a recomputed expected probability.
P1_TOL = 1e-12


def read_json(path):
    """Read a gzip JSON file."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_records(path):
    """Yield the sample records of a gzip JSON-lines file."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_records(path, records):
    """Write sample records as gzip JSON lines with sorted keys, without file name or timestamp in the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(temporary, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as stream:
        for record in records:
            stream.write((json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
    os.replace(temporary, path)


def variant_tag(variant, gates):
    """Seed tag of a multi-fault variant; a one-fault variant uses the tag of its mutant."""
    if len(gates) == 1:
        return MUTANT_TAG.format(slot=variant["slots"][0])
    return VARIANT_TAG.format(seed=variant["seed"], faults=len(gates), gates=",".join(str(g) for g in gates))


def run(population, circuit, output, threads=1, shots=SHOTS):
    """Execute the correct circuit and every mutant or variant of `circuit`; write and return the records."""
    dataset = read_json(DATASET)
    entry = dataset["circuits"][circuit]
    path = CIRCUIT_DIR / circuit
    if file_sha256(path) != dataset["source_files"][circuit]:
        raise ValueError(f"{circuit} differs from the file recorded in the dataset")
    qc = QuantumCircuit.from_qasm_file(path)
    plan = CheckpointPlan(qc, circuit, entry["plan"])
    udag = second_read_unitaries(plan)
    check_second_read_unitaries(udag, plan)
    evolver = StateEvolver(threads)

    def sample(name, tested, tag):
        return {"circuit": circuit, "sample": name,
                **execute_sample(tested, plan, tag, udag, shots=shots, evolver=evolver)}

    records = [sample("correct", qc, CORRECT_TAG)]
    if population == "single":
        for mutant in entry["mutants"]:
            slot = mutant["slot"]
            if slot["output_equivalent"]:
                records.append({"circuit": circuit, "sample": slot["slot_id"], "status": "output-equivalent"})
                continue
            tested = apply_manifest_slot(qc, slot)
            records.append(sample(slot["slot_id"], tested, MUTANT_TAG.format(slot=slot["slot_id"])))
    else:
        slots = {mutant["slot"]["slot_id"]: mutant["slot"] for mutant in entry["mutants"]}
        for variant in read_json(MULTI_DATASET)["circuits"][circuit]["variants"]:
            chosen = [slots[name] for name in variant["slots"]]
            gates = [slot["gate"] for slot in chosen]
            tested = apply_manifest_slots(qc, chosen)
            if validate_layout(qc, tested) != sorted(gates):
                raise ValueError(f"{variant['variant']}: changed gates differ from the variant's slots")
            record = sample(variant["variant"], tested, variant_tag(variant, gates))
            if record["status"] == "complete":
                record.update(multi_fault_localization(record["reads"], gates, plan.cone))
            records.append(record)
    write_records(output, records)
    return records


class _Cones(dict):
    """{(gate, qubit): gate indices of the backward causal cone}, computed on first use."""

    def __init__(self, qc):
        super().__init__()
        self.qc = qc

    def __missing__(self, node):
        self[node] = set(causal_cone(self.qc, *node)[0])
        return self[node]


class _Expected(dict):
    """{(gate, qubit): probability of measuring 1 in the original circuit}, filled on request."""

    def __init__(self, qc):
        super().__init__()
        self.qc = qc

    def fill(self, nodes):
        """Compute the probabilities of the nodes that are not stored yet."""
        new = {node for node in nodes if node not in self
               and 0 <= node[0] < len(self.qc.data) and 0 <= node[1] < self.qc.num_qubits}
        if new:
            self.update({node: float(rho[1, 1].real) for node, rho in marginals(self.qc, new).items()})


class _Reference:
    """Dataset entries, sample identities, cones and expected probabilities for recomputing stored records."""

    def __init__(self):
        self.dataset = read_json(DATASET)
        self.variants = None
        self.current = (None, None, None, None)

    def circuit(self, name):
        """(dataset entry, cones, expected probabilities) of a circuit; the last circuit stays loaded."""
        if self.current[0] != name:
            path = CIRCUIT_DIR / name
            if file_sha256(path) != self.dataset["source_files"][name]:
                raise ValueError(f"{name} differs from the file recorded in the dataset")
            qc = QuantumCircuit.from_qasm_file(path)
            self.current = (name, self.dataset["circuits"][name], _Cones(qc), _Expected(qc))
        return self.current[1:]

    def sample(self, record):
        """(seed tag, changed gates in slot order, output-equivalent, multi-fault variant) of a record's sample."""
        entry = self.circuit(record["circuit"])[0]
        name = record["sample"]
        if name == "correct":
            return CORRECT_TAG, [], False, False
        slots = {mutant["slot"]["slot_id"]: mutant["slot"] for mutant in entry["mutants"]}
        if name in slots:
            return MUTANT_TAG.format(slot=name), [slots[name]["gate"]], slots[name]["output_equivalent"], False
        if self.variants is None:
            self.variants = read_json(MULTI_DATASET)["circuits"]
        variant = next(v for v in self.variants[record["circuit"]]["variants"] if v["variant"] == name)
        gates = [slots[slot]["gate"] for slot in variant["slots"]]
        return variant_tag(variant, gates), gates, False, True


def check_record(record, reference, flag=read_flag):
    """Recompute one record from the original circuit and its stored counts; return the fields that differ."""
    entry, cone, p1 = reference.circuit(record["circuit"])
    plan = entry["plan"]
    tag, gates, equivalent, variant = reference.sample(record)
    if record["status"] == "output-equivalent":
        return [] if equivalent else ["status"]
    if record["status"] != "complete" or equivalent:
        return ["status"]
    issues = []
    mids = sorted((group["gate_index"], q) for group in plan["monitor_groups"] for q in group["qubits"])
    family = 2 * len(mids) + plan["deployed_final_read_count"]
    if record["family_size"] != family or record["alpha_read"] != ALPHA / family:
        issues.append("family_size")
    if record["changed_gates"] != sorted(gates):
        issues.append("changed_gates")
    batch_of = {gate: batch["batch"] for batch in plan["batches"] for gate in batch["nodes"]}
    reads = record["reads"]
    for kind in ("first", "second"):
        if sorted((tuple(r["node"]), r["batch"]) for r in reads if r["read"] == kind) != [
                (node, batch_of[node[0]]) for node in mids]:
            issues.append(f"{kind} reads")
    finals = [r for r in reads if r["read"] == "final"]
    if (len(finals) != plan["deployed_final_read_count"] or any(r["batch"] != 0 for r in finals)
            or len({(tuple(r["node"]), r["read"]) for r in reads}) != len(reads)):
        issues.append("final reads")
    if [(b["batch"], b["seed"], b["qubits"]) for b in record["batches"]] != [
            (b["batch"], _seed32(record["circuit"], tag, *BATCH_SEED_LABELS, b["batch"]),
             plan["original_qubits"] + b["cost"]) for b in plan["batches"]]:
        issues.append("batches")
    p1.fill({tuple(r["node"]) for r in reads if r["read"] != "second"})
    for r in reads:
        expected_p1 = 0.0 if r["read"] == "second" else p1.get(tuple(r["node"]))
        if (r["shots"] != SHOTS or not 0 <= r["count1"] <= r["shots"] or expected_p1 is None
                or abs(r["p1_expected"] - expected_p1) > (0.0 if r["read"] == "second" else P1_TOL)
                or r["flag"] is not bool(flag(r["read"], r["count1"], r["shots"], r["p1_expected"],
                                              record["alpha_read"]))):
            issues.append(f"read {r['node']} {r['read']}")
    expected = decision(reads, record["changed_gates"], cone)
    if variant:
        expected.update(multi_fault_localization(reads, gates, cone))
    issues.extend(key for key, value in expected.items() if record.get(key) != value)
    return issues


def check(paths):
    """Recompute every record of the files; print and return the records that differ."""
    reference = _Reference()
    flag = functools.lru_cache(maxsize=None)(read_flag)
    checked, differing = 0, []
    for path in paths:
        for record in read_records(path):
            checked += 1
            issues = check_record(record, reference, flag)
            if issues:
                differing.append({"circuit": record["circuit"], "sample": record["sample"], "fields": issues})
    print(json.dumps({"records": checked, "differing": len(differing)}))
    for item in differing:
        print(json.dumps(item))
    return differing


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    runner = actions.add_parser("run", help="execute one circuit and write its records")
    runner.add_argument("--population", choices=("single", "multi"), required=True,
                        help="single-fault mutants or multi-fault variants")
    runner.add_argument("--circuit", required=True, help="file name in quantum_circuits/")
    runner.add_argument("--output", required=True, help="gzip JSON-lines file to write")
    runner.add_argument("--threads", type=int, default=1, help="Qiskit Aer threads")
    checker = actions.add_parser(
        "check", help="recompute the seeds, expected probabilities, flags and decisions of record files")
    checker.add_argument("records", nargs="+", help="gzip JSON-lines record files")
    args = parser.parse_args()
    if args.action == "run":
        records = run(args.population, args.circuit, args.output, args.threads)
        print(json.dumps({"circuit": args.circuit, "records": len(records),
                          "complete": sum(r["status"] == "complete" for r in records),
                          "detected": sum(bool(r.get("detected")) for r in records)}))
        if any(r["status"] == "incomplete" for r in records):
            raise SystemExit(1)
    elif check(args.records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
