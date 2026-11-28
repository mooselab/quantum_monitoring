"""Prepare, run, aggregate and check the noise evaluation and the small-angle sweep.

``prepare`` writes the run configuration. ``run`` executes one circuit at one
noise scale: for every method the calibration executions of the original
circuit, the correct-circuit tests and every mutant or sweep variant. It
writes one record per method. ``aggregate`` collects the records into one
gzip JSON-lines file per method and an index with checksums. ``check``
compares the collected files with the index and recomputes every seed and,
from the stored counts, every flag.

Record: {"circuit", "scale", "method", "family_size",
         "executions": [{"nodes", "reads" (QMon), "qubits"}],
         "calibration": [{"seed", "shots", "count", "trials"}],
         "tests": [{"sample", "executions": [{"seed", "shots", "count", "trials"}], "flag"}]}.
"count" and "trials" have one entry per node: outcomes 1 and shots (QMon,
statistical), or first failures and shots with no earlier failure
(projection, dynamic ancilla).
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import rq4_small_angle
from rq3_realexec_eval import _seed32
from rq4_noise_circuits import (
    METHODS, executions, family_size, load_circuit, mutant_circuits, plan_templates_payload,
    plan_unitaries_payload, read_circuit_list, select_circuits, use_templates_payload, use_unitaries_payload,
)
from rq4_noise_model import load_profile, simulate
from rq4_noise_tests import ALPHA, read_counts, sample_flag, tested_counts

SCHEMA = "qmon-rq4-noise-v1"
POPULATIONS = ("mutants", "small_angle")
SCALES = [0., .25, .5, 1., 2.]
TEST_SHOTS = 8192
CALIBRATION_SHOTS = 32768
CORRECT_REPEATS = 20
# Seed literal of the stored records.
BASE_SEED = 20261031
# Labels hashed into the simulator seeds of each method.
SEED_LABELS = {
    "qmon": ("qmon_dual", "batch"),
    "statistical": ("statistical_equal_unit", "separate"),
    "projection": ("projection", "batch"),
    "dynamic_ancilla": ("dynamic_ancilla", "batch"),
}


def dumps(value):
    """Compact JSON text with sorted keys."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save_json(path, value):
    """Write a JSON file with sorted keys through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def record_name(circuit, scale, method):
    """File name of the record of one circuit, noise scale and method."""
    return f"{circuit[:-5]}__s{scale:g}__{method}.json"


def samples_of(population, qc, plan, name, entries):
    """Mutants or sweep variants of one circuit as ``[{"id", "circuit", "metadata"}]``."""
    if population == "mutants":
        return mutant_circuits(qc, name, entries)
    if population == "small_angle":
        return rq4_small_angle.variants(qc, plan, name)
    raise ValueError(f"unknown population {population!r}")


def prepare(population):
    """Return the run configuration of ``population``, with one dynamic-ancilla template set per circuit."""
    if population not in POPULATIONS:
        raise ValueError(f"unknown population {population!r}")
    circuits = read_circuit_list()
    if circuits != select_circuits():
        raise ValueError("The circuit list differs from the selection rule")
    if population == "small_angle":
        allowed, circuits = set(circuits), read_circuit_list(rq4_small_angle.CIRCUITS)
        missing = [n for n in circuits if n not in allowed]
        if missing:
            raise ValueError(f"sweep circuits outside the noise evaluation set: {missing}")
    config = {
        "schema": SCHEMA, "population": population, "circuits": circuits,
        "methods": list(METHODS), "scales": list(SCALES),
        "test_shots": TEST_SHOTS, "calibration_shots": CALIBRATION_SHOTS,
        "correct_repeats": CORRECT_REPEATS, "alpha": ALPHA, "base_seed": BASE_SEED,
        "noise_profile": load_profile(), "samples": {}, "second_read_unitaries": {},
        "dynamic_ancilla_templates": {},
    }
    for name in circuits:
        qc, plan, entries = load_circuit(name)
        samples = samples_of(population, qc, plan, name, entries)
        for method in METHODS:
            executions(qc, plan, method)  # raises if a circuit of the method cannot be built
        config["samples"][name] = [s["metadata"] for s in samples]
        config["second_read_unitaries"][name] = plan_unitaries_payload(plan)
        config["dynamic_ancilla_templates"][name] = [
            {"scales": list(SCALES), "templates": plan_templates_payload(plan)}]
    return config


def run_method(config, circuit, scale, method, qc, plan, samples):
    """Execute one circuit, noise scale and method; return the record."""
    label, mode = SEED_LABELS[method]
    family = family_size(plan, method)
    reference = executions(qc, plan, method)

    def layout(units):
        return [(u["nodes"], u["bits"], u.get("reads"), u["circuit"].num_clbits, u["circuit"].num_qubits)
                for u in units]

    def observe(unit, shots, tag):
        seed = _seed32(config["base_seed"], circuit, scale, label, mode, tag, unit["execution"])
        counts = simulate(unit["circuit"], config["noise_profile"], scale, shots, seed)
        count, trials = tested_counts(
            method, read_counts(counts, unit["circuit"].num_clbits, unit["bits"], shots), shots)
        return {"seed": seed, "shots": shots, "count": count, "trials": trials}

    record = {"circuit": circuit, "scale": scale, "method": method, "family_size": family,
              "executions": [], "calibration": [], "tests": []}
    for unit in reference:
        entry = {"nodes": unit["nodes"], "qubits": unit["circuit"].num_qubits}
        if "reads" in unit:
            entry["reads"] = unit["reads"]
        record["executions"].append(entry)
        record["calibration"].append(observe(unit, config["calibration_shots"], "calibration"))
    tests = [(f"correct_{i:02d}", qc) for i in range(config["correct_repeats"])]
    tests += [(s["id"], s["circuit"]) for s in samples]
    for tag, candidate in tests:
        units = reference if candidate is qc else executions(candidate, plan, method)
        if layout(units) != layout(reference):
            raise ValueError("The circuits of a sample differ in layout from those of the original circuit")
        observed = [observe(unit, config["test_shots"], tag) for unit in units]
        record["tests"].append({"sample": tag, "executions": observed,
                                "flag": sample_flag(method, record["calibration"], observed, family,
                                                    config["alpha"])})
    return record


def run(config, circuit, scale, directory):
    """Execute every method on one circuit and noise scale; write one record file per method."""
    if circuit not in config["circuits"] or scale not in config["scales"]:
        raise ValueError("Circuit or noise scale is outside the configuration")
    qc, plan, entries = load_circuit(circuit)
    samples = samples_of(config["population"], qc, plan, circuit, entries)
    if [s["metadata"] for s in samples] != config["samples"][circuit]:
        raise ValueError("The samples differ from the configuration")
    use_unitaries_payload(plan, config["second_read_unitaries"][circuit])
    templates = [t["templates"] for t in config["dynamic_ancilla_templates"][circuit] if scale in t["scales"]]
    if len(templates) != 1:
        raise ValueError("The configuration needs one set of dynamic-ancilla templates for the noise scale")
    use_templates_payload(plan, templates[0])
    for method in config["methods"]:
        destination = Path(directory) / record_name(circuit, scale, method)
        record = run_method(config, circuit, scale, method, qc, plan, samples)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
        temporary.write_text(dumps(record) + "\n")
        os.replace(temporary, destination)
        print(json.dumps({"circuit": circuit, "scale": scale, "method": method,
                          "tests": len(record["tests"])}), flush=True)


def check_record(config, record):
    """Check the samples, shots, seeds and flags of one record against the configuration and its counts."""
    circuit, method, family = record["circuit"], record["method"], record["family_size"]
    label, mode = SEED_LABELS[method]

    def seeds(tag, units):
        return [_seed32(config["base_seed"], circuit, record["scale"], label, mode, tag, index)
                for index in range(len(units))]

    expected = [f"correct_{i:02d}" for i in range(config["correct_repeats"])]
    expected += [s["sample"] for s in config["samples"][circuit]]
    if [t["sample"] for t in record["tests"]] != expected:
        raise ValueError(f"{circuit}: samples differ from the configuration")
    if sum(len(e["nodes"]) for e in record["executions"]) != family:
        raise ValueError(f"{circuit}: executions do not contain family_size reads")
    if any(c["shots"] != config["calibration_shots"] for c in record["calibration"]):
        raise ValueError(f"{circuit}: calibration shots differ from the configuration")
    if [c["seed"] for c in record["calibration"]] != seeds("calibration", record["calibration"]):
        raise ValueError(f"{circuit}: calibration seeds differ from the seed rule")
    for test in record["tests"]:
        if [e["seed"] for e in test["executions"]] != seeds(test["sample"], test["executions"]):
            raise ValueError(f"{circuit}: seeds of {test['sample']} differ from the seed rule")
        if any(e["shots"] != config["test_shots"] for e in test["executions"]):
            raise ValueError(f"{circuit}: test shots differ from the configuration")
        if test["flag"] is not sample_flag(method, record["calibration"], test["executions"], family,
                                           config["alpha"]):
            raise ValueError(f"{circuit}: stored flag of {test['sample']} differs from its counts")


def aggregate(config, directory, output):
    """Collect the record files of ``directory`` into ``output``: records_<method>.jsonl.gz and index.json."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = {"schema": SCHEMA, "files": {}, "records": []}
    for method in config["methods"]:
        name = f"records_{method}.jsonl.gz"
        temporary = output / (name + f".{os.getpid()}.tmp")
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            for circuit in config["circuits"]:
                for scale in config["scales"]:
                    record = json.loads((Path(directory) / record_name(circuit, scale, method)).read_text())
                    if (record["circuit"], record["scale"], record["method"]) != (circuit, scale, method):
                        raise ValueError(f"{circuit}: record identity differs from its file name")
                    line = (dumps(record) + "\n").encode()
                    stream.write(line)
                    index["records"].append({
                        "circuit": circuit, "scale": scale, "method": method, "file": name,
                        "tests": len(record["tests"]), "sha256": hashlib.sha256(line).hexdigest()})
        os.replace(temporary, output / name)
        index["files"][name] = hashlib.sha256((output / name).read_bytes()).hexdigest()
    save_json(output / "index.json", index)
    return index


def read_records(directory, method):
    """Yield the records of one method from a result directory."""
    with gzip.open(Path(directory) / f"records_{method}.jsonl.gz", "rt") as stream:
        for line in stream:
            yield json.loads(line)


def check(directory, methods=None):
    """Compare the record files of a result directory with its index and recompute their seeds and flags."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "index.json").read_text())
    tests = 0
    for method in methods or config["methods"]:
        name = f"records_{method}.jsonl.gz"
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != index["files"][name]:
            raise ValueError(f"{name} differs from the index")
        entries = [e for e in index["records"] if e["method"] == method]
        expected = [(c, s) for c in config["circuits"] for s in config["scales"]]
        if [(e["circuit"], e["scale"]) for e in entries] != expected:
            raise ValueError(f"{name}: index entries differ from the configuration")
        with gzip.open(directory / name, "rb") as stream:
            for entry, line in zip(entries, stream, strict=True):
                record = json.loads(line)
                if ((record["circuit"], record["scale"], record["method"]) != (entry["circuit"], entry["scale"], method)
                        or hashlib.sha256(line).hexdigest() != entry["sha256"]):
                    raise ValueError(f"{name}: record of {entry['circuit']} differs from the index")
                check_record(config, record)
                tests += len(record["tests"])
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare", help="write the run configuration")
    p.add_argument("--population", choices=POPULATIONS, required=True,
                   help="mutants of the noise evaluation or variants of the small-angle sweep")
    p.add_argument("--output", type=Path, required=True, help="configuration file to write")
    p = sub.add_parser("run", help="execute one circuit at one noise scale")
    p.add_argument("--config", type=Path, required=True, help="run configuration (config.json)")
    p.add_argument("--circuit", required=True, help="file name in quantum_circuits/")
    p.add_argument("--scale", type=float, required=True, help="noise scale listed in the configuration")
    p.add_argument("--output", type=Path, required=True, help="directory for the record files")
    p = sub.add_parser("aggregate", help="collect record files")
    p.add_argument("--config", type=Path, required=True, help="run configuration (config.json)")
    p.add_argument("--records", type=Path, required=True, help="directory with the record files")
    p.add_argument("--output", type=Path, required=True, help="directory for the collected files")
    p = sub.add_parser("check", help="recompute the seeds and flags of collected record files")
    p.add_argument("--directory", type=Path, required=True, help="result directory")
    p.add_argument("--method", choices=METHODS, action="append", help="method to check (default: all)")
    args = parser.parse_args()
    if args.action == "prepare":
        save_json(args.output, prepare(args.population))
        return
    if args.action == "check":
        print(json.dumps({"checked_tests": check(args.directory, args.method)}))
        return
    config = json.loads(args.config.read_text())
    if config["schema"] != SCHEMA:
        raise ValueError("Unknown configuration schema")
    if args.action == "run":
        run(config, args.circuit, args.scale, args.output)
    else:
        index = aggregate(config, args.records, args.output)
        print(json.dumps({"records": len(index["records"])}))


if __name__ == "__main__":
    main()
