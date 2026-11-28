"""Per-location results and figure of the RQ1 forced-monitor evaluation.

  python src/rq1_forced_monitor_figure.py records RUN_FILE [RUN_FILE ...]
  python src/rq1_forced_monitor_figure.py figure

`records` reads the output of `rq1_full_tightness.py merge`, or the outputs of
`rq1_full_tightness.py run` for all circuits, and writes
results/core/rq1_forced_monitor.csv.gz, one row per gate-qubit location:
circuit, gate, gate_name, qubit, instrumented_qubits, det_rho, infidelity,
residual (|infidelity - 3 det_rho|). Rows are sorted by circuit, gate and
qubit.

`figure` reads that file and writes
results/figures/fig_entanglement_disturbance.pdf and .png and the `rq1` entry
of results/figures/figure_metadata.json.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results" / "core" / "rq1_forced_monitor.csv.gz"
FIGURES = ROOT / "results" / "figures"
FIGURE_NAME = "fig_entanglement_disturbance"
COLUMNS = (
    "circuit", "gate", "gate_name", "qubit", "instrumented_qubits",
    "det_rho", "infidelity", "residual",
)
LAW_TOLERANCE = 1e-12
ZERO_TOLERANCE = 1e-12
SELECTION_KEY = "plotting_policy"  # key of figure_metadata.json


def location_rows(runs):
    """Return the sorted rows of the given runs; every location must be evaluated."""
    rows = []
    for run in runs:
        for result in run["circuit_results"]:
            for point in result["points"]:
                if point["status"] != "success":
                    raise SystemExit(
                        f"{point['circuit']} gate {point['gate']} qubit {point['qubit']}: "
                        f"status {point['status']}"
                    )
                rows.append((
                    point["circuit"], point["gate"], point["gate_name"], point["qubit"],
                    point["instrumented_qubits"], point["det_rho"],
                    point["state_infidelity"], point["law_abs_error"],
                ))
    rows.sort(key=lambda row: (row[0], row[1], row[3]))
    keys = [(row[0], row[1], row[3]) for row in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("a location occurs more than once")
    return rows


def write_records(rows, path=RECORDS):
    """Write the rows as gzip-compressed CSV, without file name or timestamp in the header."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([repr(value) if isinstance(value, float) else value for value in row])
    temporary = Path(str(path) + ".tmp")
    with open(temporary, "wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as stream:
        stream.write(text.getvalue().encode("ascii"))
    os.replace(temporary, path)


def read_records(path=RECORDS):
    """Read the per-location rows; numeric columns are converted."""
    with gzip.open(path, "rt", encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ("gate", "qubit", "instrumented_qubits"):
            row[name] = int(row[name])
        for name in ("det_rho", "infidelity", "residual"):
            row[name] = float(row[name])
    return rows


def summary(rows, path=RECORDS):
    """Counts and the largest residual of the per-location rows."""
    return {
        "law_violation_count": sum(row["residual"] > LAW_TOLERANCE for row in rows),
        "maximum_absolute_law_residual": max(row["residual"] for row in rows),
        "numerical_zero_count_at_1e-12": sum(row["det_rho"] <= ZERO_TOLERANCE for row in rows),
        "plotted_exact_evaluation_count": len(rows),
        SELECTION_KEY: "all exact successful evaluations; no subsampling",
        "positive_score_count": sum(row["det_rho"] > ZERO_TOLERANCE for row in rows),
        "retained_plot_data": "../core/" + Path(path).name,
        "retained_plot_data_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "terminal_point_counts": {"success": len(rows)},
    }


def draw(rows, directory=FIGURES):
    """Draw state infidelity against det(rho_q) as a hexagonal-bin count plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.22,
    }):
        figure, axis = plt.subplots(figsize=(3.5, 2.65), constrained_layout=True)
        density = axis.hexbin(
            [row["det_rho"] for row in rows],
            [row["infidelity"] for row in rows],
            gridsize=58,
            bins="log",
            mincnt=1,
            extent=(-0.005, 0.255, -0.015, 0.78),
            cmap="viridis",
            linewidths=0,
            rasterized=True,
        )
        colorbar = figure.colorbar(density, ax=axis, pad=0.02, aspect=24)
        colorbar.set_label("Number of evaluations per hexagonal bin", fontsize=7)
        axis.set_xlabel(r"Local determinant $\det\rho_q(i)$")
        axis.set_ylabel(r"State infidelity $1-F$")
        axis.set_xlim(-0.005, 0.26)
        axis.set_ylim(-0.015, 0.78)
        figure.savefig(directory / (FIGURE_NAME + ".png"), bbox_inches="tight")
        figure.savefig(
            directory / (FIGURE_NAME + ".pdf"), bbox_inches="tight",
            metadata={"CreationDate": None},
        )
        plt.close(figure)


def write_metadata(entry, directory=FIGURES):
    """Replace the `rq1` entry of figure_metadata.json."""
    path = directory / "figure_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["rq1"] = entry
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    records = commands.add_parser("records", help="write the per-location results file")
    records.add_argument(
        "run_files", nargs="+", help="outputs of rq1_full_tightness.py merge or run"
    )
    commands.add_parser("figure", help="draw the figure and write its metadata")
    args = parser.parse_args()
    if args.command == "records":
        runs = []
        for path in args.run_files:
            with open(path, encoding="ascii") as stream:
                runs.append(json.load(stream))
        rows = location_rows(runs)
        write_records(rows)
        print(f"{RECORDS.relative_to(ROOT)}: {len(rows)} locations")
    else:
        rows = read_records()
        entry = summary(rows)
        draw(rows)
        write_metadata(entry)
        print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
