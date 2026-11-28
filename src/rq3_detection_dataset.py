"""Build inputs/rq3_detection_dataset.json.gz, the shared input of the RQ3 detection experiments.

  python src/rq3_detection_dataset.py [--output FILE]

For each of the 238 circuits the file holds the stored QMon deployment plan,
the 15 mutants of the mutation list with their candidate and deployment
coverage, and the stored outcomes of the separate-checkpoint statistical,
projection and dynamic-ancilla assertions and of MQT on the mutants and on
the correct circuit. The outcomes come from results/rq3/rq3_mutant.pkl and
results/rq3/rq3_falsealarm.pkl.
"""
import argparse
import copy
import gzip
import json
import os
import pickle
from pathlib import Path

from rq3_manifest import file_sha256, normalize_key, stable_hash

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "inputs" / "rq3_detection_dataset.json.gz"
SCHEMA = "qmon-rq3-detection-dataset-v1"
MANIFEST_PATH = "inputs/rq3_single_error_manifest.json"
KEYS_PATH = "inputs/rq3_circuits.txt"
MUTANT_PATH = "results/rq3/rq3_mutant.pkl"
CORRECT_PATH = "results/rq3/rq3_falsealarm.pkl"
INPUT_PATHS = (MANIFEST_PATH, KEYS_PATH, MUTANT_PATH, CORRECT_PATH)
# Method keys of the two result files and their names in the dataset.
METHODS = {"statistical": "statistical", "proq": "projection", "liu": "dynamic_ancilla", "mqt": "mqt"}
MUTANT_FIELDS = ("complete", "detected", "first_node", "loc_hit", "loc_precision", "status")
CORRECT_FIELDS = ("complete", "false_alarm", "n_flagged", "status", "conditional_false_alarm")
# Record fields of rq3_mutant.pkl and the mutation-list fields they must equal.
IDENTITY_FIELDS = {"circuit": "circuit", "seed": "seed", "slot_ordinal": "ordinal",
                   "mut_gate": "gate", "original": "original", "replacement": "replacement",
                   "mutant_qasm_sha256": "mutant_qasm_sha256",
                   "equivalent": "output_equivalent", "output_l1": "output_l1"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _outcomes(methods, fields):
    """Selected fields of the stored outcome of each assertion method and MQT."""
    out = {}
    for stored, name in METHODS.items():
        _require(methods[stored].get("complete") is True, f"Incomplete stored outcome: {stored}")
        out[name] = copy.deepcopy({k: methods[stored][k] for k in fields if k in methods[stored]})
    return out


def assemble(manifest, mutants, correct, sources, input_hashes):
    """Join the mutation list with the stored plans and outcomes."""
    manifest_hash = manifest["manifest_sha256"]
    _require(manifest_hash == stable_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"}),
             "Mutation-list checksum mismatch")
    by_slot = {s["slot_id"]: s for s in manifest["slots"]}
    circuits, seen = {}, set()
    for record in mutants["records"]:
        identity = record.get("slot_id")
        _require(identity in by_slot and identity not in seen, f"Duplicate/unknown mutation: {identity}")
        seen.add(identity)
        slot = by_slot[identity]
        _require(all(record.get(rk) == slot[sk] for rk, sk in IDENTITY_FIELDS.items()),
                 f"Stored mutation differs from the mutation list: {identity}")
        key = slot["circuit"]
        if key not in circuits:
            circuits[key] = {"plan": copy.deepcopy(record["qmon_plan"]), "mutants": []}
        entry, plan = circuits[key], circuits[key]["plan"]
        _require(record["qmon_plan"] == plan and plan["source_qasm_sha256"] == slot["source_qasm_sha256"],
                 f"Stored plan mismatch: {identity}")
        full, deployed = record.get("in_scope_full"), record.get("in_scope_qmon")
        if slot["output_equivalent"]:
            _require(record.get("methods") == {}, f"Output-equivalent mutant has stored outcomes: {identity}")
            assertions = {}
        else:
            assertions = _outcomes(record["methods"], MUTANT_FIELDS)
        entry["mutants"].append({"slot": copy.deepcopy(slot), "candidate_covered": full,
                                  "deployment_covered": deployed, "assertions": assertions})
    _require(seen == set(by_slot) and set(circuits) == set(sources), "Incomplete mutation inventory")
    for record in correct["records"]:
        key = record.get("circuit")
        _require(key in circuits and "correct" not in circuits[key], f"Duplicate/unknown correct circuit: {key}")
        _require(record.get("qmon_plan") == circuits[key]["plan"], f"Stored plan mismatch: {key}")
        circuits[key]["correct"] = {"assertions": _outcomes(record["methods"], CORRECT_FIELDS)}
    for entry in circuits.values():
        entry["mutants"].sort(key=lambda row: (row["slot"]["seed"], row["slot"]["ordinal"]))
    return {"schema": SCHEMA, "manifest_sha256": manifest_hash,
            "source_results_sha256": dict(sorted(input_hashes.items())),
            "source_files": dict(sorted(sources.items())),
            "circuits": dict(sorted(circuits.items()))}


def build_dataset(root=ROOT):
    """Read the mutation list and the two result files under `root` and return the dataset."""
    root = Path(root)
    hashes = {name: file_sha256(root / name) for name in INPUT_PATHS}
    manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    keys = [line.split("#", 1)[0].strip() for line in (root / KEYS_PATH).read_text(encoding="utf-8").splitlines()]
    keys = [normalize_key(key) for key in keys if key]
    sources = {key: file_sha256(root / "quantum_circuits" / key) for key in keys}
    with (root / MUTANT_PATH).open("rb") as stream:
        mutants = pickle.load(stream)
    with (root / CORRECT_PATH).open("rb") as stream:
        correct = pickle.load(stream)
    return assemble(manifest, mutants, correct, sources, hashes)


def write_dataset(dataset, path=OUTPUT):
    """Write the dataset as gzip JSON with sorted keys, without file name or timestamp in the header."""
    path = Path(path)
    text = json.dumps(dataset, sort_keys=True, separators=(",", ":")) + "\n"
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(temporary, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as stream:
        stream.write(text.encode("utf-8"))
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(OUTPUT), help="gzip JSON file to write")
    args = parser.parse_args()
    dataset = build_dataset()
    write_dataset(dataset, args.output)
    print(json.dumps({"circuits": len(dataset["circuits"]),
                      "mutants": sum(len(entry["mutants"]) for entry in dataset["circuits"].values())}))


if __name__ == "__main__":
    main()
