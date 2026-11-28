"""Tests of the RQ1 per-location results file and of its figure metadata."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from qiskit import QuantumCircuit

import rq1_forced_monitor_figure as figure
import rq1_full_tightness as rq1

ROOT = Path(__file__).resolve().parents[1]


def _point(circuit, gate, qubit, det_rho, status="success"):
    infidelity = 3.0 * det_rho + 1e-15
    return {
        "circuit": circuit, "gate": gate, "gate_name": "cx", "qubit": qubit,
        "status": status, "instrumented_qubits": 3, "det_rho": det_rho,
        "state_infidelity": infidelity,
        "law_abs_error": abs(infidelity - 3.0 * det_rho),
    }


def _run(*points):
    return {"circuit_results": [{"points": list(points)}]}


class RecordFileTests(unittest.TestCase):
    def test_rows_are_sorted_and_read_back_unchanged(self):
        run = _run(
            _point("b.qasm", 1, 1, 0.25), _point("b.qasm", 1, 0, 0.25),
            _point("a.qasm", 10, 0, 0.1), _point("a.qasm", 2, 0, 0.0),
        )
        rows = figure.location_rows([run])
        self.assertEqual(
            [row[:2] + row[3:4] for row in rows],
            [("a.qasm", 2, 0), ("a.qasm", 10, 0), ("b.qasm", 1, 0), ("b.qasm", 1, 1)],
        )
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first.csv.gz"
            second = Path(temporary) / "second.csv.gz"
            figure.write_records(rows, first)
            figure.write_records(rows, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            stored = figure.read_records(first)
            self.assertEqual(
                [tuple(row[name] for name in figure.COLUMNS) for row in stored], rows
            )
            entry = figure.summary(stored, first)
        self.assertEqual(entry["plotted_exact_evaluation_count"], 4)
        self.assertEqual(entry["numerical_zero_count_at_1e-12"], 1)
        self.assertEqual(entry["positive_score_count"], 3)
        self.assertEqual(entry["law_violation_count"], 0)
        self.assertEqual(entry["retained_plot_data"], "../core/first.csv.gz")

    def test_location_without_evaluation_is_refused(self):
        run = _run(_point("a.qasm", 0, 0, 0.0), _point("a.qasm", 1, 0, 0.1, "timeout"))
        with self.assertRaisesRegex(SystemExit, "a.qasm gate 1 qubit 0: status timeout"):
            figure.location_rows([run])
        twice = _run(_point("a.qasm", 0, 0, 0.0))
        with self.assertRaisesRegex(SystemExit, "more than once"):
            figure.location_rows([twice, twice])


class StoredResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = figure.read_records()

    def test_every_location_of_the_310_circuits_has_one_row(self):
        keys = [(row["circuit"], row["gate"], row["qubit"]) for row in self.rows]
        self.assertEqual(len(keys), 56386)
        self.assertEqual(keys, sorted(set(keys)))
        circuits = [entry["circuit"] for entry in rq1.resolve_circuit_corpus()["circuits"]]
        counts = Counter(row["circuit"] for row in self.rows)
        self.assertEqual(len(circuits), 310)
        self.assertEqual(sorted(counts), sorted(circuits))
        summary = json.loads((ROOT / "results" / "core" / "summary.json").read_text())
        self.assertEqual(len(keys), summary["rq1"]["acted_points"])
        for name in ("dj_indep_qiskit_3.qasm", "ghz_indep_qiskit_5.qasm"):
            qc = QuantumCircuit.from_qasm_file(str(ROOT / "quantum_circuits" / name))
            self.assertEqual(
                [key[1:] for key in keys if key[0] == name],
                sorted((row["gate"], row["qubit"]) for row in rq1.enumerate_acted_points(qc)),
            )

    def test_stored_values_satisfy_the_law(self):
        for row in self.rows:
            self.assertEqual(row["residual"], abs(row["infidelity"] - 3.0 * row["det_rho"]))
            self.assertLessEqual(row["residual"], rq1.LAW_TOLERANCE)
            self.assertGreaterEqual(row["det_rho"], 0.0)
            self.assertLessEqual(row["det_rho"], 0.25 + 1e-12)
        self.assertEqual(max(row["instrumented_qubits"] for row in self.rows), 27)

    def test_figure_metadata_matches_the_rows(self):
        metadata = json.loads(
            (ROOT / "results" / "figures" / "figure_metadata.json").read_text()
        )
        self.assertEqual(metadata["rq1"], figure.summary(self.rows))
        self.assertEqual(metadata["rq1"]["plotted_exact_evaluation_count"], 56386)
        self.assertEqual(metadata["rq1"]["law_violation_count"], 0)


if __name__ == "__main__":
    unittest.main()
