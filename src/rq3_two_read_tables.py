"""Tables of the RQ3 two-read detection experiment from the stored records.

  python src/rq3_two_read_tables.py

Reads results/rq3_two_read/{single,multi}_fault_records.jsonl.gz and the two
datasets in inputs/, and writes results/rq3_two_read/tables.json and
tables.txt: single-fault detection, localization and false alarms of QMon and
of the stored assertion and MQT outcomes, the miss analysis, and detection
and localization with one, two or three simultaneous faults.

Rates over seeds are the mean and sample standard deviation of the per-seed
rates of seeds 1 to 5.
"""
import argparse
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

from qiskit import QuantumCircuit
from scipy.stats import binomtest

from circuit_families import canonical_family_of
from mps_analysis import causal_cone
from rq3_two_read_run import read_json, read_records

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rq3_two_read"
SEEDS = (1, 2, 3, 4, 5)
METHODS = ("qmon", "statistical", "projection", "dynamic_ancilla", "mqt")
SPARSE = 20
Z95 = 1.959963984540054


def wilson(k, n):
    """95% Wilson score interval of k/n."""
    p = k / n
    den = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / den
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / den
    return [centre - half, centre + half]


def binom_two_sided(k, n, p):
    """Exact two-sided binomial p-value of k outcomes 1 in n shots; 0 or 1 when p is 0 or 1."""
    if p <= 0.0:
        return 0.0 if k > 0 else 1.0
    if p >= 1.0:
        return 0.0 if k < n else 1.0
    return float(binomtest(k, n, p, alternative="two-sided").pvalue)


def seed_rate(rows, value):
    """Pooled count and per-seed summary of a 0/1 value over rows with a "seed" field."""
    rates = []
    for seed in SEEDS:
        group = [row for row in rows if row["seed"] == seed]
        if group:
            rates.append(sum(value(row) for row in group) / len(group))
    hits = sum(value(row) for row in rows)
    return {"count": hits, "n": len(rows), "rate": hits / len(rows) if rows else None,
            "seed_mean": statistics.mean(rates) if rates else None,
            "seed_sd": statistics.stdev(rates) if len(rates) >= 2 else 0.0, "seeds": len(rates)}


def localization(rows, method):
    """Mean localization precision over the detected mutants: per-seed means, then mean and SD over seeds."""
    means = []
    for seed in SEEDS:
        detected = [row[method] for row in rows if row["seed"] == seed and row[method]["detected"]]
        means.append(statistics.mean(r["loc_precision"] for r in detected))
    return {"n_detected": sum(row[method]["detected"] for row in rows),
            "seed_mean": statistics.mean(means), "seed_sd": statistics.stdev(means)}


def single_fault_rows(dataset, records):
    """(one row per non-output-equivalent mutant, QMon records of the correct circuits)."""
    rows, correct = [], {}
    for circuit, entry in dataset["circuits"].items():
        for mutant in entry["mutants"]:
            slot = mutant["slot"]
            if slot["output_equivalent"]:
                continue
            record = records[(circuit, slot["slot_id"])]
            if record["status"] != "complete":
                raise ValueError(f"{slot['slot_id']}: no complete record")
            rows.append({"circuit": circuit, "seed": slot["seed"], "gate": slot["gate"],
                         "family": canonical_family_of(circuit), "arity": len(slot["original"]["qubits"]),
                         "replacement": f"{slot['original']['name']}->{slot['replacement']['name']}",
                         "candidate_covered": mutant["candidate_covered"],
                         "deployment_covered": mutant["deployment_covered"],
                         "qmon": record, **mutant["assertions"]})
        correct[circuit] = records[(circuit, "correct")]
    return rows, correct


def group_cones(circuit, plan):
    """{monitored gate: gate indices in the backward causal cones of its monitor group}."""
    qc = QuantumCircuit.from_qasm_file(ROOT / "quantum_circuits" / circuit)
    return {group["gate_index"]: set().union(*(causal_cone(qc, group["gate_index"], q)[0] for q in group["qubits"]))
            for group in plan["monitor_groups"]}


def affected_mid_reads(row, plan, cones):
    """Mid-circuit reads of a mutant's record whose monitor group has the changed gate in its backward cones."""
    affected = {(group["gate_index"], q) for group in plan["monitor_groups"]
                if row["gate"] in cones[group["gate_index"]] for q in group["qubits"]}
    return [read for read in row["qmon"]["reads"] if read["read"] != "final" and tuple(read["node"]) in affected]


def single_fault_tables(dataset, records):
    """Detection, localization and false alarms of every method and the QMon miss analysis."""
    rows, correct = single_fault_rows(dataset, records)
    covered = [row for row in rows if row["candidate_covered"]]
    out = {"population": {
        "mutants": sum(len(entry["mutants"]) for entry in dataset["circuits"].values()),
        "non_output_equivalent": len(rows), "candidate_covered": len(covered),
        "deployment_covered": sum(row["deployment_covered"] for row in rows),
        "correct_circuits": len(correct)}}
    out["population"]["output_equivalent"] = out["population"]["mutants"] - len(rows)
    out["methods"] = {}
    for method in METHODS:
        if method == "qmon":
            flags = [record["detected"] for record in correct.values()]
        else:
            flags = [entry["correct"]["assertions"][method]["false_alarm"] for entry in dataset["circuits"].values()]
        out["methods"][method] = {
            "detection": seed_rate(rows, lambda row: row[method]["detected"]),
            "candidate_covered_detection": seed_rate(covered, lambda row: row[method]["detected"]),
            "localization": localization(rows, method),
            "false_alarms": None if method == "mqt" else {"count": sum(flags), "n": len(flags),
                                                           "rate": sum(flags) / len(flags)}}

    def miss(row):
        return not row["qmon"]["detected"]

    def coverage(row):
        if not row["candidate_covered"]:
            return "not_candidate_covered"
        return "deployment_covered" if row["deployment_covered"] else "deployment_gap"

    misses = [row for row in rows if miss(row)]

    def strata(key, top=None, order=None):
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        items = []
        for name, group in groups.items():
            rate = seed_rate(group, miss)
            items.append({"stratum": name, "misses": rate["count"], "mutants": rate["n"], "rate": rate["rate"],
                          "seed_mean": rate["seed_mean"], "seed_sd": rate["seed_sd"],
                          "sparse": rate["n"] < SPARSE or rate["seeds"] < len(SEEDS),
                          "share_of_misses": rate["count"] / len(misses)})
        if order:
            items.sort(key=lambda item: order.index(item["stratum"]))
        else:
            items = [item for item in items if item["misses"] > 0]
            items.sort(key=lambda item: (-item["misses"], item["stratum"]))
        return items[:top]

    detected = [row for row in rows if not miss(row)]
    by_read = defaultdict(int)
    for row in detected:
        kinds = {"second" if read["read"] == "second" else "computational"
                 for read in row["qmon"]["reads"] if read["flag"]}
        by_read["both" if len(kinds) == 2 else kinds.pop()] += 1
    uncovered = [row for row in rows if not row["candidate_covered"]]
    diagnostic = {"n": 0, "first_read_p_below_0.05": 0, "first_read_p_below_0.01": 0,
                  "second_read_p_below_0.05": 0, "no_affected_mid_read": 0}
    cones = {}
    for row in misses:
        if coverage(row) != "deployment_covered":
            continue
        diagnostic["n"] += 1
        plan = dataset["circuits"][row["circuit"]]["plan"]
        if row["circuit"] not in cones:
            cones[row["circuit"]] = group_cones(row["circuit"], plan)
        p = {"first": [], "second": []}
        for read in affected_mid_reads(row, plan, cones[row["circuit"]]):
            p[read["read"]].append(binom_two_sided(read["count1"], read["shots"], read["p1_expected"]))
        if not p["first"] and not p["second"]:
            diagnostic["no_affected_mid_read"] += 1
            continue
        diagnostic["first_read_p_below_0.05"] += bool(p["first"]) and min(p["first"]) < 0.05
        diagnostic["first_read_p_below_0.01"] += bool(p["first"]) and min(p["first"]) < 0.01
        diagnostic["second_read_p_below_0.05"] += bool(p["second"]) and min(p["second"]) < 0.05
    out["misses"] = {
        **seed_rate(rows, miss), "detected": len(detected), "wilson95": wilson(len(misses), len(rows)),
        "by_family": strata(lambda row: row["family"], top=6),
        "by_replacement": strata(lambda row: row["replacement"], top=4),
        "by_arity": strata(lambda row: row["arity"], order=[2, 1]),
        "by_coverage": strata(coverage, order=["not_candidate_covered", "deployment_covered", "deployment_gap"]),
        "family_misses_not_candidate_covered": {
            family: {"misses": sum(row["family"] == family for row in misses),
                     "not_candidate_covered": sum(row["family"] == family and not row["candidate_covered"]
                                                  for row in misses)}
            for family in ("qnn", "portfolioqaoa")},
        "not_candidate_covered_detected": {
            "count": sum(not miss(row) for row in uncovered),
            "zero_precision": sum(not miss(row) and row["qmon"]["loc_precision"] == 0 for row in uncovered)},
        "detections_by_read": dict(by_read),
        "deployment_covered_misses": diagnostic}
    return out


def multi_fault_tables(dataset, records):
    """Detection of every method and QMon localization with one, two and three faults."""
    out = {}
    for faults in (1, 2, 3):
        variants = [{"seed": variant["seed"], "output_equivalent": variant["output_equivalent"],
                     "qmon": records[(circuit, variant["variant"])], **variant["assertions"]}
                    for circuit, entry in dataset["circuits"].items()
                    for variant in entry["variants"] if variant["faults"] == faults]
        if any(row["qmon"]["status"] != "complete" for row in variants):
            raise ValueError("a variant has no complete record")
        changed = [row for row in variants if not row["output_equivalent"]]
        rows = [row for row in changed if all(row[method]["complete"] for method in METHODS[1:])]
        detected = [row for row in rows if row["qmon"]["detected"]]
        any_covered = [row for row in detected if row["qmon"]["covered_faults"]]
        all_covered = [row for row in detected
                       if len(row["qmon"]["covered_faults"]) == len(row["qmon"]["changed_gates"])]
        out[str(faults)] = {
            "attempted": len(variants), "mqt_no_decision": sum(not row["mqt"]["complete"] for row in variants),
            "non_output_equivalent": len(changed),
            "mqt_no_decision_non_output_equivalent": sum(not row["mqt"]["complete"] for row in changed),
            "detection": {method: seed_rate(rows, lambda row: row[method]["detected"]) for method in METHODS},
            "any_fault_localization": seed_rate(any_covered, lambda row: row["qmon"]["loc_any"]),
            "all_fault_localization": seed_rate(all_covered, lambda row: row["qmon"]["loc_all"]),
            "detected_without_covered_fault": len(detected) - len(any_covered),
            "detected_with_uncovered_fault": len(detected) - len(all_covered)}
    flags = [records[(circuit, "correct")]["detected"] for circuit in dataset["circuits"]]
    out["false_alarms"] = {"count": sum(flags), "n": len(flags)}
    return out


def _pct(rate, with_counts=True):
    """Mean ± SD of the per-seed rates in percent, with the pooled count/n."""
    text = f"{100 * rate['seed_mean']:.1f}±{100 * rate['seed_sd']:.1f}%"
    return f"{text} ({rate['count']:,}/{rate['n']:,})" if with_counts else text


def text_report(tables):
    """Text form of the tables."""
    single, multi = tables["single_fault"], tables["multi_fault"]
    population = single["population"]
    lines = ["Single-fault detection",
             f"mutants {population['mutants']:,}; output-equivalent {population['output_equivalent']:,}; "
             f"non-output-equivalent {population['non_output_equivalent']:,}; "
             f"candidate-covered {population['candidate_covered']:,}; "
             f"deployment-covered {population['deployment_covered']:,}; "
             f"correct circuits {population['correct_circuits']}",
             "method | detection | candidate-covered detection | localization precision | false alarms"]
    for method, row in single["methods"].items():
        loc, alarms = row["localization"], row["false_alarms"]
        lines.append(f"{method} | {_pct(row['detection'])} | {_pct(row['candidate_covered_detection'])} | "
                     f"{loc['seed_mean']:.3f}±{loc['seed_sd']:.3f} (n={loc['n_detected']:,}) | "
                     + ("--" if alarms is None else
                        f"{100 * alarms['rate']:.1f}% ({alarms['count']}/{alarms['n']})"))
    misses = single["misses"]
    lines += ["", "QMon misses in the single-fault population",
              f"detected {misses['detected']:,}; missed {misses['count']:,} of {misses['n']:,}; "
              f"pooled {100 * misses['rate']:.1f}%; Wilson 95% {100 * misses['wilson95'][0]:.1f}%-"
              f"{100 * misses['wilson95'][1]:.1f}%; seeds {_pct(misses, False)}",
              "dimension | stratum | misses/mutants | pooled rate | seed rate | share of misses",
              f"† fewer than {SPARSE} mutants or fewer than five seeds with mutants"]
    for dimension in ("by_family", "by_replacement", "by_arity", "by_coverage"):
        for item in misses[dimension]:
            lines.append(f"{dimension[3:]} | {item['stratum']} | {item['misses']:,}/{item['mutants']:,} | "
                         f"{100 * item['rate']:.1f}% | {100 * item['seed_mean']:.1f}±{100 * item['seed_sd']:.1f}%"
                         f"{'†' if item['sparse'] else ''} | {100 * item['share_of_misses']:.1f}%")
    for family, counts in misses["family_misses_not_candidate_covered"].items():
        lines.append(f"{family}: {counts['not_candidate_covered']} of {counts['misses']} misses not candidate-covered")
    extra, by_read, diagnostic = (misses["not_candidate_covered_detected"], misses["detections_by_read"],
                                  misses["deployment_covered_misses"])
    lines += [f"not candidate-covered and detected: {extra['count']} ({extra['zero_precision']} with precision 0)",
              f"detections by kind of flagged read: both {by_read['both']:,}; second {by_read['second']:,}; "
              f"computational {by_read['computational']:,}",
              f"deployment-covered misses {diagnostic['n']}: affected first read with unadjusted p<0.05 in "
              f"{diagnostic['first_read_p_below_0.05']}, p<0.01 in {diagnostic['first_read_p_below_0.01']}; "
              f"affected second read with p<0.05 in {diagnostic['second_read_p_below_0.05']}; "
              f"no affected mid-circuit read in {diagnostic['no_affected_mid_read']}",
              "", "Simultaneous faults", "row | one fault | two faults | three faults"]
    for method in METHODS:
        lines.append(f"{method} detection | " + " | ".join(_pct(multi[f]["detection"][method]) for f in "123"))
    for key in ("any_fault_localization", "all_fault_localization"):
        lines.append(f"qmon {key} | " + " | ".join(_pct(multi[f][key]) for f in "123"))
    for key in ("attempted", "mqt_no_decision", "non_output_equivalent", "mqt_no_decision_non_output_equivalent",
                "detected_without_covered_fault", "detected_with_uncovered_fault"):
        lines.append(f"{key} | " + " | ".join(f"{multi[f][key]:,}" for f in "123"))
    lines.append(f"qmon false alarms {multi['false_alarms']['count']}/{multi['false_alarms']['n']}")
    return "\n".join(lines) + "\n"


def load_records(path):
    """{(circuit, sample): record} of a record file."""
    records = {}
    for record in read_records(path):
        key = (record["circuit"], record["sample"])
        if key in records:
            raise ValueError(f"Two records of {key[1]} in {key[0]}")
        records[key] = record
    return records


def build_tables(results=RESULTS):
    """Compute all tables from the record files in `results` and the datasets in inputs/."""
    single = single_fault_tables(read_json(ROOT / "inputs" / "rq3_detection_dataset.json.gz"),
                                 load_records(Path(results) / "single_fault_records.jsonl.gz"))
    multi = multi_fault_tables(read_json(ROOT / "inputs" / "rq3_multi_fault_dataset.json.gz"),
                               load_records(Path(results) / "multi_fault_records.jsonl.gz"))
    return {"single_fault": single, "multi_fault": multi}


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    tables = build_tables()
    for name, text in (("tables.json", json.dumps(tables, indent=1, sort_keys=True) + "\n"),
                       ("tables.txt", text_report(tables))):
        temporary = RESULTS / (name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, RESULTS / name)
    print(text_report(tables), end="")


if __name__ == "__main__":
    main()
