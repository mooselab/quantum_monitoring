"""Tables of the noise evaluation and the small-angle sweep from the execution records.

Reads config.json and records_<method>.jsonl.gz of a result directory and
writes tables.json and tables.txt next to them. A sample counts as detected,
or a correct-circuit test as a false alarm, when its flag is true.
"""
import argparse
import json
import statistics
from pathlib import Path

from scipy.stats import binomtest

from rq4_noise_run import read_records, save_json

ASSERTIONS = ("statistical", "projection", "dynamic_ancilla")
NAMES = {"qmon": "QMon", "statistical": "Statistical", "projection": "Projection",
         "dynamic_ancilla": "Dynamic ancilla"}


def scale_key(scale):
    """Text form of a noise scale, the key of its tables."""
    return f"{scale:g}"


def mcnemar_p(b, c):
    """Two-sided exact McNemar p-value for discordant counts ``b`` and ``c``."""
    return float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0


def format_p(p):
    """Text of a p-value.

    "1" from 0.9995, three significant digits below 0.001, four decimals below
    0.1, three decimals otherwise.
    """
    if p >= 0.9995:
        return "1"
    if p < 0.001:
        mantissa, exponent = f"{p:.2e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    return f"{p:.4f}" if p < 0.1 else f"{p:.3f}"


def load(directory):
    """Return the configuration and ``{(scale, method): {circuit: record}}`` of a result directory."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    records = {}
    for method in config["methods"]:
        for record in read_records(directory, method):
            by_circuit = records.setdefault((record["scale"], method), {})
            if record["circuit"] in by_circuit:
                raise ValueError(f"two records of {method} for {record['circuit']} at scale {record['scale']:g}")
            by_circuit[record["circuit"]] = record
    for scale in config["scales"]:
        for method in config["methods"]:
            if list(records[(scale, method)]) != config["circuits"]:
                raise ValueError(f"records of {method} at scale {scale:g} differ from the configuration")
    return config, records


def flags(config, records, scale, method):
    """Return ``(correct, samples)``: {(circuit, repetition): flag} and {(circuit, sample): flag}."""
    correct, samples = {}, {}
    repeats = config["correct_repeats"]
    for circuit, record in records[(scale, method)].items():
        for i, test in enumerate(record["tests"]):
            if i < repeats:
                correct[(circuit, i)] = test["flag"]
            else:
                samples[(circuit, test["sample"])] = test["flag"]
    return correct, samples


def false_alarms(config, correct):
    """Pooled false alarms and the mean and sample SD (%) of the rates of the repetitions."""
    circuits, repeats = config["circuits"], config["correct_repeats"]
    rates = [100 * sum(correct[(c, i)] is True for c in circuits) / len(circuits) for i in range(repeats)]
    count = sum(flag is True for flag in correct.values())
    return {"flags": count, "tests": len(correct),
            "undecided": sum(flag is None for flag in correct.values()),
            "percent": 100 * count / len(correct),
            "repetition_mean_percent": statistics.mean(rates),
            "repetition_sd_percent": statistics.stdev(rates)}


def usable_trials(config, records, scale, method):
    """Usable calibration and test trials per read over the correct-circuit tests."""
    test, calibration_zero = [], 0
    for record in records[(scale, method)].values():
        calibration_zero += sum(n == 0 for unit in record["calibration"] for n in unit["trials"])
        for item in record["tests"][:config["correct_repeats"]]:
            test += [n for unit in item["executions"] for n in unit["trials"]]
    return {"comparisons": len(test), "zero_test_trials": sum(n == 0 for n in test),
            "zero_calibration_trials": calibration_zero,
            "min": min(test), "median": statistics.median(test), "max": max(test)}


def noise_tables(config, records):
    """Detection, false alarms, paired comparisons and usable trials of the noise evaluation."""
    meta = {(c, s["sample"]): s for c in config["circuits"] for s in config["samples"][c]}
    covered = [k for k, s in meta.items() if s["candidate_covered"]]
    seeds = sorted({s["mutation_seed"] for s in meta.values()})
    tables = {
        "population": {"circuits": len(config["circuits"]), "mutants": len(meta),
                       "candidate_covered": len(covered), "not_candidate_covered": len(meta) - len(covered),
                       "correct_tests_per_scale": len(config["circuits"]) * config["correct_repeats"],
                       "test_shots": config["test_shots"], "calibration_shots": config["calibration_shots"]},
        "scales": {}, "mcnemar": {},
    }
    for scale in config["scales"]:
        row, detected = {}, {}
        for method in config["methods"]:
            correct, samples = flags(config, records, scale, method)
            if set(samples) != set(meta):
                raise ValueError(f"samples of {method} at scale {scale:g} differ from the configuration")
            detected[method] = {k for k, flag in samples.items() if flag is True}
            by_seed = []
            for seed in seeds:
                keys = [k for k, s in meta.items() if s["mutation_seed"] == seed]
                by_seed.append({"seed": seed, "detected": sum(k in detected[method] for k in keys),
                                "total": len(keys)})
            rates = [100 * s["detected"] / s["total"] for s in by_seed]
            hits = sum(k in detected[method] for k in covered)
            row[method] = {
                "candidate_covered": {"detected": hits, "total": len(covered),
                                      "percent": 100 * hits / len(covered)},
                "all": {"detected": len(detected[method]), "total": len(meta),
                        "seed_mean_percent": statistics.mean(rates),
                        "seed_sd_percent": statistics.stdev(rates), "by_seed": by_seed},
                "false_alarms": false_alarms(config, correct),
                "usable_trials": usable_trials(config, records, scale, method),
            }
        tables["scales"][scale_key(scale)] = row
        tables["mcnemar"][scale_key(scale)] = {}
        for method in ASSERTIONS:
            b = sum(k in detected["qmon"] and k not in detected[method] for k in covered)
            c = sum(k in detected[method] and k not in detected["qmon"] for k in covered)
            tables["mcnemar"][scale_key(scale)][method] = {"qmon_only": b, "other_only": c, "p": mcnemar_p(b, c)}
    return tables


def noise_text(tables):
    """Lines of tables.txt for the noise evaluation."""
    lines = []
    pop = tables["population"]
    lines.append(f"Circuits {pop['circuits']}; mutants {pop['mutants']}: {pop['candidate_covered']} "
                 f"candidate-covered, {pop['not_candidate_covered']} not; "
                 f"correct-circuit tests per method and scale {pop['correct_tests_per_scale']}")
    methods = list(NAMES)
    lines += ["", "Candidate-covered detection (%) / false alarms (%), mean +- sample SD of the repetition rates"]
    lines.append(f"{'Scale':<6}" + "".join(f"{NAMES[m]:>24}" for m in methods))
    for scale, row in tables["scales"].items():
        cells = [f"{row[m]['candidate_covered']['percent']:.1f} / "
                 f"{row[m]['false_alarms']['repetition_mean_percent']:.2f}+-"
                 f"{row[m]['false_alarms']['repetition_sd_percent']:.2f}" for m in methods]
        lines.append(f"{scale:<6}" + "".join(f"{c:>24}" for c in cells))
    lines += ["", "Candidate-covered detections / pooled false alarms"]
    lines.append(f"{'Scale':<6}" + "".join(f"{NAMES[m]:>24}" for m in methods))
    for scale, row in tables["scales"].items():
        cells = [f"{row[m]['candidate_covered']['detected']}/{row[m]['candidate_covered']['total']}  "
                 f"{row[m]['false_alarms']['flags']}/{row[m]['false_alarms']['tests']}" for m in methods]
        lines.append(f"{scale:<6}" + "".join(f"{c:>24}" for c in cells))
    lines += ["", "All-mutant detection (%), mean +- sample SD over the mutation seeds (pooled detections)"]
    lines.append(f"{'Scale':<6}" + "".join(f"{NAMES[m]:>26}" for m in methods))
    for scale, row in tables["scales"].items():
        cells = [f"{row[m]['all']['seed_mean_percent']:.1f}+-{row[m]['all']['seed_sd_percent']:.1f} "
                 f"({row[m]['all']['detected']}/{row[m]['all']['total']})" for m in methods]
        lines.append(f"{scale:<6}" + "".join(f"{c:>26}" for c in cells))
    lines += ["", "Candidate-covered mutants: QMon-only / other-only detections and exact McNemar p"]
    lines.append(f"{'Scale':<6}" + "".join(f"{NAMES[m]:>26}" for m in ASSERTIONS))
    for scale, row in tables["mcnemar"].items():
        cells = [f"{row[m]['qmon_only']}/{row[m]['other_only']}  p={format_p(row[m]['p'])}" for m in ASSERTIONS]
        lines.append(f"{scale:<6}" + "".join(f"{c:>26}" for c in cells))
    lines += ["", "Usable trials per read over the correct-circuit tests: "
                  "comparisons, zero calibration, zero test, min/median/max test"]
    for scale, row in tables["scales"].items():
        for m in methods:
            u = row[m]["usable_trials"]
            lines.append(f"{scale:<6}{NAMES[m]:<17}{u['comparisons']:>7}{u['zero_calibration_trials']:>4}"
                         f"{u['zero_test_trials']:>5}  {u['min']}/{u['median']:g}/{u['max']}"
                         f"  undecided tests {row[m]['false_alarms']['undecided']}")
    return lines


def sweep_tables(config, records):
    """Detected candidate-covered variants per fault and magnitude, false alarms and population counts."""
    meta = {(c, s["sample"]): s for c in config["circuits"] for s in config["samples"][c]}
    sites = {(c, s["gate_index"]): s for (c, _), s in meta.items()}
    covered_sites = [k for k, s in sites.items() if s["candidate_covered"]]
    groups = sorted({(s["fault"], abs(s["delta_rad"])) for s in meta.values()})
    tables = {
        "population": {
            "circuits": len(config["circuits"]), "sites": len(sites),
            "site_gates": {g: sum(s["gate_name"] == g for s in sites.values())
                           for g in sorted({s["gate_name"] for s in sites.values()})},
            "variants": len(meta),
            "parameter_faults": sum(s["fault"] == "parameter" for s in meta.values()),
            "phase_faults": sum(s["fault"] == "phase" for s in meta.values()),
            "candidate_covered_variants": sum(s["candidate_covered"] for s in meta.values()),
            "not_candidate_covered_variants": sum(not s["candidate_covered"] for s in meta.values()),
            "candidate_covered_sites": len(covered_sites),
            "candidate_covered_site_gates": sorted({sites[k]["gate_name"] for k in covered_sites}),
            "circuits_with_candidate_covered_sites": len({c for c, _ in covered_sites}),
            "correct_tests_per_scale": len(config["circuits"]) * config["correct_repeats"],
        },
        "scales": {},
    }
    for scale in config["scales"]:
        rows = []
        for fault, delta in groups:
            keys = [k for k, s in meta.items() if s["candidate_covered"]
                    and (s["fault"], abs(s["delta_rad"])) == (fault, delta)]
            row = {"fault": fault, "delta_rad": delta, "variants": len(keys)}
            for method in config["methods"]:
                _, samples = flags(config, records, scale, method)
                row[method] = sum(samples[k] is True for k in keys)
            rows.append(row)
        alarms = {}
        for method in config["methods"]:
            correct, _ = flags(config, records, scale, method)
            alarms[method] = {"flags": sum(f is True for f in correct.values()), "tests": len(correct)}
        tables["scales"][scale_key(scale)] = {"detected": rows, "false_alarms": alarms}
    return tables


def sweep_text(tables):
    """Lines of tables.txt for the small-angle sweep."""
    pop = tables["population"]
    methods = ("qmon", "projection", "dynamic_ancilla", "statistical")
    lines = [
        f"Circuits {pop['circuits']}; sites {pop['sites']} "
        f"({', '.join(f'{n} {g}' for g, n in pop['site_gates'].items())}); variants {pop['variants']}: "
        f"{pop['parameter_faults']} parameter faults, {pop['phase_faults']} phase faults",
        f"Candidate-covered: {pop['candidate_covered_variants']} variants at {pop['candidate_covered_sites']} "
        f"{'/'.join(pop['candidate_covered_site_gates'])} sites in "
        f"{pop['circuits_with_candidate_covered_sites']} circuits; "
        f"{pop['not_candidate_covered_variants']} variants not covered; "
        f"correct-circuit tests per method and scale {pop['correct_tests_per_scale']}",
        "", "Detected / candidate-covered variants; FA: flags / correct-circuit tests",
        f"{'Scale':<6}{'Fault / delta (rad)':<22}" + "".join(f"{NAMES[m]:>17}" for m in methods),
    ]
    for scale, entry in tables["scales"].items():
        for row in entry["detected"]:
            label = f"{row['fault'].capitalize()} / {row['delta_rad']:g}"
            lines.append(f"{scale:<6}{label:<22}" + "".join(f"{f'{row[m]}/{row['variants']}':>17}" for m in methods))
        alarms = entry["false_alarms"]
        lines.append(f"{scale:<6}{'FA':<22}"
                     + "".join(f"{f'{alarms[m]['flags']}/{alarms[m]['tests']}':>17}" for m in methods))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="result directory with config.json and the record files")
    args = parser.parse_args()
    config, records = load(args.directory)
    if config["population"] == "mutants":
        tables = noise_tables(config, records)
        lines = noise_text(tables)
    else:
        tables = sweep_tables(config, records)
        lines = sweep_text(tables)
    save_json(args.directory / "tables.json", tables)
    (args.directory / "tables.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
