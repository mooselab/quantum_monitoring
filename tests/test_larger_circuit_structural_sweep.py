"""Focused tests for the larger-circuit structural Qmax sweep."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import pathlib
import random
import tempfile
import unittest
from unittest import mock

from qiskit import QuantumCircuit

import larger_circuit_structural_sweep as sweep
import scalability_v2 as scalability
from batch_partition import first_fit_decreasing_partition


class ForwardBitsetConeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_solver = os.environ.get("QMON_MILP_SOLVER")
        os.environ["QMON_MILP_SOLVER"] = "cbc"

    def tearDown(self) -> None:
        if self.previous_solver is None:
            os.environ.pop("QMON_MILP_SOLVER", None)
        else:
            os.environ["QMON_MILP_SOLVER"] = self.previous_solver

    def assert_matches_canonical(
        self, circuit: QuantumCircuit, nodes: dict[int, list[int]]
    ) -> None:
        expected = scalability.build_instrumentation_metrics(
            circuit,
            nodes,
            refinement_node_limit=0,
        )
        observed = sweep.build_structure_bitset(circuit, nodes)
        self.assertEqual(
            observed, sweep.structure_from_instrumentation(expected)
        )

    def test_single_and_two_qubit_cones_match_backward_reachability(self) -> None:
        circuit = QuantumCircuit(4)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.x(2)
        circuit.cx(1, 2)
        circuit.z(3)
        circuit.cx(2, 3)
        nodes = {
            gate: [
                circuit.find_bit(qubit).index
                for qubit in instruction.qubits
            ]
            for gate, instruction in enumerate(circuit.data)
        }
        self.assert_matches_canonical(circuit, nodes)

    def test_terminal_measurement_removes_only_free_final_reads(self) -> None:
        circuit = QuantumCircuit(3, 3)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.x(2)
        circuit.barrier()
        circuit.measure(range(3), range(3))
        nodes = {0: [0], 1: [0, 1], 2: [2]}
        self.assert_matches_canonical(circuit, nodes)
        structure = sweep.build_structure_bitset(circuit, nodes)
        self.assertEqual(structure["free_final_read_event_count"], 3)
        self.assertEqual(structure["candidate_monitor_event_count"], 1)

    def test_same_gate_group_uses_union_cone_once(self) -> None:
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.x(1)
        circuit.cx(0, 1)
        circuit.cx(1, 2)
        nodes = {2: [0, 1], 3: [1, 2]}
        self.assert_matches_canonical(circuit, nodes)
        structure = sweep.build_structure_bitset(circuit, nodes)
        self.assertEqual(
            [row["gate"] for row in structure["gate_node_costs"]],
            [2, 3],
        )
        self.assertEqual(
            structure["gate_node_costs"][0]["monitor_event_count"], 2
        )

    def test_entangle_then_uncompute_cones_remain_structural(self) -> None:
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.cx(0, 1)
        circuit.h(0)
        circuit.cx(1, 2)
        nodes = {3: [0], 4: [1, 2]}
        self.assert_matches_canonical(circuit, nodes)

    def test_mid_circuit_measurement_is_rejected(self) -> None:
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        circuit.cx(0, 1)
        with self.assertRaisesRegex(
            sweep.SweepError, "mid-circuit measurement"
        ):
            sweep._assert_supported_static_circuit(circuit)

    def test_reset_is_rejected(self) -> None:
        circuit = QuantumCircuit(1)
        circuit.h(0)
        circuit.reset(0)
        with self.assertRaisesRegex(sweep.SweepError, "reset"):
            sweep._assert_supported_static_circuit(circuit)


class RetainedSourceResultTests(unittest.TestCase):
    """The sweep reads the retained 144-circuit result file."""

    SUBSET_PATH = (
        pathlib.Path(__file__).resolve().parents[1]
        / "results"
        / "larger_circuits"
        / "larger_circuits_144.jsonl"
    )
    SUMMARY_PATH = SUBSET_PATH.with_name("structural_summary.json")
    COSTS_PATH = SUBSET_PATH.with_name("structural_costs.json.gz")
    # Qmax: fully deployable circuits, group and location coverage (%),
    # batches (mean, median, P75), multiplier (mean, median, P75).
    REPORTED_PLANNING = {
        60: (118, 37.89, 37.74, (797.08, 6, 85), (1595.3, 12.7, 242.6)),
        70: (118, 41.88, 42.41, (761.98, 6, 85), (1623.0, 14.7, 234.7)),
        80: (133, 68.26, 69.09, (1529.53, 6, 121), (3088.2, 24.8, 354.0)),
        90: (133, 68.51, 69.43, (1299.02, 5.5, 97), (2862.7, 28.2, 343.0)),
        100: (144, 100.0, 100.0, (2163.0, 5, 156), (4424.4, 28.9, 436.4)),
    }

    def test_only_the_144_record_input_is_accepted(self) -> None:
        self.assertEqual(
            sweep.SOURCE_RECORD_COUNT, sweep.SELECTOR_COMPLETE_EXTENSION_COUNT
        )

    def test_retained_source_loads_and_covers_the_144_cases(
        self,
    ) -> None:
        if not self.SUBSET_PATH.exists():
            self.skipTest("the shipped selector-complete subset is absent")
        self.assertEqual(
            sweep.file_sha256(self.SUBSET_PATH), sweep.SOURCE_ARTIFACT_SHA256
        )
        records = sweep.load_source_records(self.SUBSET_PATH)
        self.assertEqual(len(records), sweep.SOURCE_RECORD_COUNT)
        selected = sweep.selector_complete_extensions(records)
        self.assertEqual(
            len(selected), sweep.SELECTOR_COMPLETE_EXTENSION_COUNT
        )

    def test_other_source_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "unpinned.jsonl"
            path.write_text('{"attempt_id": "extension:ae:q15"}\n')
            with self.assertRaisesRegex(
                sweep.SweepError, "checksum mismatch"
            ):
                sweep.load_source_records(path)

    def test_result_field_update_preserves_values_and_integrity(self) -> None:
        manifest_path = self.SUBSET_PATH.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        seal = manifest.pop("manifest_sha256")
        self.assertEqual(seal, scalability.stable_hash(manifest))
        self.assertEqual(manifest["records_jsonl"]["size"], self.SUBSET_PATH.stat().st_size)
        self.assertEqual(
            manifest["records_jsonl"]["sha256"], sweep.SOURCE_ARTIFACT_SHA256
        )
        changed_format = manifest["format_change"]
        self.assertEqual(changed_format["record_schema_after"], scalability.SCHEMA_VERSION)
        excluded = {"schema_version", "provenance", "fingerprints", "record_sha256"}
        values_digest = hashlib.sha256()
        with self.SUBSET_PATH.open("rb") as source:
            for line, identity in zip(source, manifest["records"], strict=True):
                record = json.loads(line)
                self.assertEqual(record["attempt_id"], identity["attempt_id"])
                self.assertEqual(record["schema_version"], scalability.SCHEMA_VERSION)
                self.assertEqual(record["record_sha256"], identity["record_sha256"])
                self.assertEqual(record["record_sha256"], scalability._record_sha256(record))
                self.assertEqual(
                    hashlib.sha256(line.rstrip(b"\n")).hexdigest(),
                    identity["record_line_sha256"],
                )
                config = record["provenance"]["protocol_config"]
                self.assertEqual(config["schema_version"], scalability.SCHEMA_VERSION)
                self.assertEqual(
                    record["fingerprints"]["config_sha256"],
                    scalability.stable_hash(config),
                )
                self.assertEqual(
                    config["base_criterion_reference"], scalability.BASE_CRITERION_REFERENCE
                )
                self.assertEqual(
                    config["base_mps_crosscheck_reference"],
                    scalability.BASE_MPS_CROSSCHECK_REFERENCE,
                )
                values = {key: value for key, value in record.items() if key not in excluded}
                values_digest.update(
                    json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
                    + b"\n"
                )
        self.assertEqual(
            values_digest.hexdigest(), changed_format["unchanged_result_values_sha256"]
        )

    def test_reported_summary_matches_the_retained_source(self) -> None:
        summary = json.loads(self.SUMMARY_PATH.read_text(encoding="ascii"))
        source = summary["source"]
        self.assertEqual(
            source["records_sha256"], sweep.SOURCE_ARTIFACT_SHA256
        )
        plot_path = self.SUBSET_PATH.with_name(source["plot_data"])
        self.assertEqual(
            source["plot_data_sha256"],
            hashlib.sha256(plot_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(source["structural_costs"], self.COSTS_PATH.name)
        self.assertEqual(
            source["structural_costs_sha256"],
            sweep.file_sha256(self.COSTS_PATH),
        )
        self.assertEqual(summary["population"]["circuits"], 144)
        rows = summary["structural_planning"]["reported_rounded_values"]
        self.assertEqual([row["qmax"] for row in rows], list(sweep.QMAX_VALUES))
        self.assertEqual(rows[-1]["fully_deployable"], 144)
        self.assertEqual(rows[-1]["selected_group_coverage_percent"], 100.0)

    def test_summary_holds_the_reported_planning_values(self) -> None:
        summary = json.loads(self.SUMMARY_PATH.read_text(encoding="ascii"))
        planning = summary["structural_planning"]
        self.assertEqual(
            planning["operation_multiplier"]["formula"],
            "(B*m + 2*G + 5*E + N_reset) / m",
        )
        observed = {
            row["qmax"]: (
                row["fully_deployable"],
                row["selected_group_coverage_percent"],
                row["selected_location_coverage_percent"],
                tuple(
                    row["batch_count"][key]
                    for key in ("mean", "median", "percentile_75")
                ),
                tuple(
                    row["operation_multiplier"][key]
                    for key in ("mean", "median", "percentile_75")
                ),
            )
            for row in planning[sweep.REPORT_ROWS_KEY]
        }
        self.assertEqual(observed, self.REPORTED_PLANNING)
        largest = planning[sweep.REPORT_ROWS_KEY][-1]
        self.assertEqual(largest["batch_count"]["maximum"], 134893)
        self.assertEqual(largest["operation_multiplier"]["maximum"], 229306.3)

    def test_summary_rows_without_an_ilp_check_are_recomputed(self) -> None:
        summary = json.loads(self.SUMMARY_PATH.read_text(encoding="ascii"))
        records = sweep.load_source_records(self.SUBSET_PATH)
        with gzip.open(self.COSTS_PATH, "rt", encoding="ascii") as handle:
            costs = json.load(handle)
        structures = sweep.stored_structures(records, costs)
        checked = []

        def keep_ffd_plan(structure, qmax):
            checked.append((structure["original_qubits"], qmax))
            return sweep.ffd_plan(structure, qmax)

        with mock.patch.object(sweep, "partition_structure", keep_ffd_plan):
            rows = sweep.reported_planning(structures)[sweep.REPORT_ROWS_KEY]
        # One plan reaches the ILP check: extension:hhl:q20 at Qmax = 60.
        self.assertEqual(checked, [(20, 60)])
        stored = summary["structural_planning"][sweep.REPORT_ROWS_KEY]
        self.assertEqual(rows[1:], stored[1:])
        for key in (
            "fully_deployable",
            "selected_group_coverage_percent",
            "selected_location_coverage_percent",
        ):
            self.assertEqual(rows[0][key], stored[0][key])

    @unittest.skipUnless(
        importlib.util.find_spec("gurobipy"), "gurobipy is not installed"
    )
    def test_summary_is_recomputed_from_the_stored_group_costs(self) -> None:
        summary = json.loads(self.SUMMARY_PATH.read_text(encoding="ascii"))
        records = sweep.load_source_records(self.SUBSET_PATH)
        with gzip.open(self.COSTS_PATH, "rt", encoding="ascii") as handle:
            costs = json.load(handle)
        structures = sweep.stored_structures(records, costs)
        self.assertEqual(
            sum(row["candidate_gate_node_count"] for row in structures),
            summary["candidate_selection"]["selected_groups"],
        )
        self.assertEqual(
            sum(row["candidate_monitor_event_count"] for row in structures),
            summary["candidate_selection"]["selected_locations"],
        )
        with mock.patch.dict(os.environ, {"QMON_MILP_SOLVER": "gurobi"}):
            planning = sweep.reported_planning(structures)
        self.assertEqual(planning, summary["structural_planning"])

    @unittest.skipUnless(
        importlib.util.find_spec("gurobipy"), "gurobipy is not installed"
    )
    def test_ilp_check_gives_21_batches_for_hhl_q20_at_qmax_60(self) -> None:
        records = sweep.load_source_records(self.SUBSET_PATH)
        record = next(
            row for row in records if row["attempt_id"] == "extension:hhl:q20"
        )
        structure = sweep.structure_from_instrumentation(
            record["instrumentation"]
        )
        self.assertEqual(sweep.ffd_plan(structure, 60)["batch_count"], 22)
        with mock.patch.dict(os.environ, {"QMON_MILP_SOLVER": "gurobi"}):
            plan = sweep.ffd_ilp_plan(structure, 60)
        self.assertEqual(plan["batch_count"], 21)


class SweepPartitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_solver = os.environ.get("QMON_MILP_SOLVER")
        os.environ["QMON_MILP_SOLVER"] = "cbc"

    def tearDown(self) -> None:
        if self.previous_solver is None:
            os.environ.pop("QMON_MILP_SOLVER", None)
        else:
            os.environ["QMON_MILP_SOLVER"] = self.previous_solver

    def test_sweep_excludes_qmax_24(self) -> None:
        self.assertEqual(sweep.QMAX_VALUES, (60, 70, 80, 90, 100))
        self.assertNotIn(24, sweep.QMAX_VALUES)

    def test_family_inventory_sums_to_144(self) -> None:
        self.assertEqual(sum(sweep.EXPECTED_FAMILY_COUNTS.values()), 144)
        self.assertEqual(len(sweep.EXPECTED_FAMILY_COUNTS), 27)

    def test_coverage_is_monotone_with_capacity(self) -> None:
        structure = {
            "original_qubits": 50,
            "original_unitary_gate_count_m": 20,
            "monitorable_node_count": 4,
            "monitorable_gate_node_count": 4,
            "candidate_monitor_event_count": 4,
            "candidate_gate_node_count": 4,
            "terminally_measured_qubits": [],
            "free_final_read_event_count": 0,
            "diagnostic_selected_per_event_cone_gate_occurrences": 20,
            "diagnostic_selected_per_event_cone_qubit_occurrences": 20,
            "diagnostic_candidate_per_event_cone_gate_occurrences": 20,
            "diagnostic_candidate_per_event_cone_qubit_occurrences": 20,
            "diagnostic_selected_per_event_extra_cone_qubit_occurrences": 16,
            "gate_node_costs": [
                {
                    "gate": gate,
                    "monitor_qubits": [gate % 2],
                    "monitor_event_count": 1,
                    "extra_qubit_demand": demand,
                    "cone_qubit_union_count": demand + 1,
                    "cone_gate_union_count": gate + 1,
                }
                for gate, demand in enumerate((5, 15, 25, 45))
            ],
        }
        rows = [
            sweep.partition_structure(structure, qmax)
            for qmax in sweep.QMAX_VALUES
        ]
        coverages = [row["deployed_gate_node_coverage"] for row in rows]
        self.assertEqual(coverages, sorted(coverages))
        self.assertEqual(rows[0]["deployed_gate_node_count"], 1)
        self.assertEqual(rows[-1]["deployed_gate_node_count"], 4)
        self.assertFalse(rows[0]["fully_deployable"])
        self.assertTrue(rows[-1]["fully_deployable"])

    def test_operation_counts_use_two_reads_and_two_replays(self) -> None:
        structure = {
            "original_qubits": 50,
            "original_unitary_gate_count_m": 20,
            "monitorable_node_count": 5,
            "monitorable_gate_node_count": 4,
            "candidate_monitor_event_count": 5,
            "candidate_gate_node_count": 4,
            "terminally_measured_qubits": [],
            "free_final_read_event_count": 0,
            "diagnostic_selected_per_event_cone_gate_occurrences": 20,
            "diagnostic_selected_per_event_cone_qubit_occurrences": 20,
            "diagnostic_candidate_per_event_cone_gate_occurrences": 20,
            "diagnostic_candidate_per_event_cone_qubit_occurrences": 20,
            "diagnostic_selected_per_event_extra_cone_qubit_occurrences": 16,
            "gate_node_costs": [
                {
                    "gate": gate,
                    "monitor_qubits": [0, 1] if gate == 3 else [0],
                    "monitor_event_count": 2 if gate == 3 else 1,
                    "extra_qubit_demand": demand,
                    "cone_qubit_union_count": demand + 1,
                    "cone_gate_union_count": gate + 1,
                }
                for gate, demand in enumerate((5, 15, 25, 45))
            ],
        }
        # Qmax = 70: B = 1, G = 3, E = 2, N_reset = 20.
        # Qmax = 100: B = 2, G = 10, E = 5, N_reset = 90.
        expected = {
            70: (1, 6, 2, 4, 4, 20, 20 + 6 + 10 + 20),
            100: (2, 20, 5, 10, 10, 90, 40 + 20 + 25 + 90),
        }
        for qmax, counts in expected.items():
            row = sweep.partition_structure(structure, qmax)
            self.assertEqual(
                (
                    row["batch_count"],
                    row["planned_replay_gate_executions"],
                    row["planned_basis_rotation_operations"],
                    row["planned_monitor_measurement_operations"],
                    row["planned_monitor_reset_operations"],
                    row["planned_replay_ancilla_reset_operations"],
                    row["planned_total_counted_operations"],
                ),
                counts,
            )
            self.assertEqual(
                row["planned_counted_operation_multiplier"], counts[-1] / 20
            )
            plan = sweep.ffd_plan(structure, qmax)
            self.assertEqual(plan, {key: row[key] for key in plan})

    def test_ffd_batch_count_matches_first_fit_decreasing(self) -> None:
        generator = random.Random(0)
        for _ in range(200):
            capacity = generator.randint(1, 30)
            demands = [
                generator.randint(0, capacity)
                for _ in range(generator.randint(0, 40))
            ]
            constraint = {"num_oq": 10} | {
                gate: {"num_eq": demand} for gate, demand in enumerate(demands)
            }
            batches, _, _ = first_fit_decreasing_partition(
                constraint, 10 + capacity
            )
            self.assertEqual(
                sweep.ffd_batch_count(demands, capacity), len(batches)
            )

    @staticmethod
    def structure_with_demands(demands: tuple[int, ...]) -> dict:
        """Return a 50-qubit structure with one group per ancilla demand."""
        return {
            "original_qubits": 50,
            "original_unitary_gate_count_m": 20,
            "monitorable_node_count": len(demands),
            "monitorable_gate_node_count": len(demands),
            "candidate_monitor_event_count": len(demands),
            "candidate_gate_node_count": len(demands),
            "terminally_measured_qubits": [],
            "free_final_read_event_count": 0,
            "diagnostic_selected_per_event_cone_gate_occurrences": 0,
            "diagnostic_selected_per_event_cone_qubit_occurrences": 0,
            "diagnostic_candidate_per_event_cone_gate_occurrences": 0,
            "diagnostic_candidate_per_event_cone_qubit_occurrences": 0,
            "diagnostic_selected_per_event_extra_cone_qubit_occurrences": 0,
            "gate_node_costs": [
                {
                    "gate": gate,
                    "monitor_qubits": [0],
                    "monitor_event_count": 1,
                    "extra_qubit_demand": demand,
                    "cone_qubit_union_count": demand + 1,
                    "cone_gate_union_count": 1,
                }
                for gate, demand in enumerate(demands)
            ],
        }

    def test_lower_bound_is_at_most_the_minimum_batch_count(self) -> None:
        def minimum_batch_count(demands: list[int], capacity: int) -> int:
            best = len(demands)

            def place(index: int, loads: list[int]) -> None:
                nonlocal best
                if len(loads) >= best:
                    return
                if index == len(demands):
                    best = len(loads)
                    return
                for batch, load in enumerate(loads):
                    if load + demands[index] <= capacity:
                        loads[batch] += demands[index]
                        place(index + 1, loads)
                        loads[batch] -= demands[index]
                place(index + 1, loads + [demands[index]])

            place(0, [])
            return best

        self.assertEqual(
            sweep.batch_count_lower_bound([4, 4, 3, 3, 3, 3], 10), 2
        )
        self.assertEqual(
            sweep.batch_count_lower_bound([6, 6, 6, 5, 5, 5], 10), 5
        )
        generator = random.Random(0)
        for _ in range(300):
            capacity = generator.randint(1, 12)
            demands = [
                generator.randint(0, capacity)
                for _ in range(generator.randint(0, 8))
            ]
            minimum = minimum_batch_count(demands, capacity)
            self.assertLessEqual(
                sweep.batch_count_lower_bound(demands, capacity), minimum
            )
            self.assertLessEqual(
                minimum, sweep.ffd_batch_count(demands, capacity)
            )

    def test_ilp_check_takes_one_fewer_batch(self) -> None:
        # FFD: (4, 4), (3, 3, 3), (3). One fewer: (4, 3, 3), (4, 3, 3).
        structure = self.structure_with_demands((4, 4, 3, 3, 3, 3))
        self.assertEqual(sweep.ffd_plan(structure, 60)["batch_count"], 3)
        plan = sweep.ffd_ilp_plan(structure, 60)
        self.assertEqual(plan["batch_count"], 2)
        # B = 2, m = 20, G = 6, E = 6, N_reset = 20.
        self.assertEqual(
            plan["planned_total_counted_operations"], 40 + 12 + 30 + 20
        )

    def test_ilp_check_is_skipped_at_the_lower_bound(self) -> None:
        structure = self.structure_with_demands((6, 6, 6, 5, 5, 5))
        with mock.patch.object(sweep, "partition_structure") as partition:
            plan = sweep.ffd_ilp_plan(structure, 60)
        partition.assert_not_called()
        self.assertEqual(plan["batch_count"], 5)
        self.assertEqual(plan, sweep.ffd_plan(structure, 60))

    def test_ilp_check_runs_for_at_most_120_groups(self) -> None:
        demands = (4, 4, 3, 3, 3, 3)
        for groups, batch_count in ((120, 2), (121, 3)):
            structure = self.structure_with_demands(
                demands + (groups - len(demands)) * (0,)
            )
            self.assertEqual(
                sweep.ffd_ilp_plan(structure, 60)["batch_count"], batch_count
            )

    def test_structure_tamper_is_rejected(self) -> None:
        structure = {
            "original_qubits": 2,
            "original_unitary_gate_count_m": 1,
            "monitorable_node_count": 1,
            "monitorable_gate_node_count": 1,
            "candidate_monitor_event_count": 2,
            "candidate_gate_node_count": 1,
            "terminally_measured_qubits": [],
            "free_final_read_event_count": 0,
            "diagnostic_selected_per_event_cone_gate_occurrences": 1,
            "diagnostic_selected_per_event_cone_qubit_occurrences": 1,
            "diagnostic_candidate_per_event_cone_gate_occurrences": 1,
            "diagnostic_candidate_per_event_cone_qubit_occurrences": 1,
            "diagnostic_selected_per_event_extra_cone_qubit_occurrences": 0,
            "gate_node_costs": [
                {
                    "gate": 0,
                    "monitor_qubits": [0],
                    "monitor_event_count": 1,
                    "extra_qubit_demand": 0,
                    "cone_qubit_union_count": 1,
                    "cone_gate_union_count": 1,
                }
            ],
        }
        with self.assertRaisesRegex(
            sweep.SweepError, "candidate monitor-event count drifted"
        ):
            sweep.validate_structure(structure)

    def test_distribution_reports_nearest_rank_quartiles(self) -> None:
        observed = sweep._distribution([1, 2, 3, 4])
        self.assertEqual(observed["quartile_1"], 1)
        self.assertEqual(observed["median"], 2.5)
        self.assertEqual(observed["quartile_3"], 3)


if __name__ == "__main__":
    unittest.main()
