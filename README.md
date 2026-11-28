# QMon Replication Package

This repository accompanies [QMon: Monitoring the Execution of Quantum Circuits with Mid-Circuit Measurement and Reset](https://arxiv.org/abs/2512.13422). It contains the analyzed circuits, the research implementation, focused tests, and the result files used by the paper.

## Data Sets

- `quantum_circuits/` contains exactly the 310 QASM circuits analyzed in RQ1
  and RQ2. Their names are listed in
  `inputs/certified_circuits.txt`.
- `inputs/rq3_circuits.txt` lists the 238-circuit RQ3 subset.
- `inputs/rq3_single_error_manifest.json` fixes the 3,570 RQ3
  single-gate mutations: 238 circuits, five seeds, and three mutations per
  circuit and seed.
- `inputs/rq3_detection_dataset.json.gz` holds, for each RQ3 circuit, the QMon
  deployment plan, the mutants with their coverage, and the outcomes of the
  separately executed assertion checkpoints and of MQT.
- `inputs/rq3_multi_fault_dataset.json.gz` holds, for each RQ3 circuit, the
  variants with one, two, and three simultaneous faults, the coverage of each
  fault, and the outcomes of the separately executed assertion checkpoints
  and of MQT (`src/multi_mutation_realexec_eval.py`).
- `inputs/rq4_circuits.txt` lists the 100 circuits of RQ4,
  `inputs/rq4_small_angle_circuits.txt` the 14 circuits of the small-angle
  sweep, and `inputs/rq4_noise_profile.json` holds the noise parameters,
  written with `qiskit-ibm-runtime` 0.47.0.
- `results/larger_circuits/` contains exactly the 144 retained
  larger-circuit records used for the 15 to 50 qubit scalability analysis.

Only the circuits, analysis code, tests, and result files needed to reproduce
the reported analyses are included.

## Repository Layout

Run all commands below from the directory containing this README,
`requirements.txt`, and `src/`. The source, tests, inputs, and results are
direct children of this project root. Default input paths are resolved from
the source files, not from a parent directory.

```text
quantum_circuits/                  310 analyzed QASM circuits
src/                               analysis and baseline implementations
tests/                             unit and integration tests
protocols/                         experiment and validation protocols
inputs/
  certified_circuits.txt           RQ1/RQ2 circuit list
  rq3_circuits.txt                 RQ3 circuit list
  rq3_single_error_manifest.json   fixed RQ3 mutations
  rq3_detection_dataset.json.gz    RQ3 plans, mutants, assertion and MQT outcomes
  rq3_multi_fault_dataset.json.gz  RQ3 variants with one to three faults
  rq4_circuits.txt                 RQ4 circuit list
  rq4_small_angle_circuits.txt     circuit list of the small-angle sweep
  rq4_noise_profile.json           RQ4 noise parameters
results/
  SHA256SUMS                       checksums for the listed result files
  core/                            RQ1, RQ2, and Qmax summaries, RQ1 results per location
  rq3/                             RQ3 deployment plans, assertion and MQT records
  rq3_two_read/                    RQ3 QMon records and tables
  rq3_matched_batch/               RQ3 records and tables at identical checkpoints and batches
  rq4_noise/                       RQ4 configuration, execution records, and tables
  rq4_small_angle/                 small-angle sweep configuration, execution records, and tables
  larger_circuits/                 144 larger-circuit records
  figures/                         figures and plotting metadata
requirements.txt                   pinned experiment dependencies
```

## Main Modules

| Module | Purpose |
| --- | --- |
| `src/fast_analysis.py` | Select monitorable gate-qubit locations from the separability test. |
| `src/circuits_selection.py` | Load circuits, collect causal cones, and construct monitored circuits. |
| `src/utilities.py` | Shared execution, grouping, replay, and ancilla-count helpers. |
| `src/exact_execution.py`, `src/verification.py` | Compare monitored execution with the original circuit. |
| `src/batch_partition.py` | Pack monitor groups into runs subject to the qubit budget. |
| `src/coverage_rq2.py` | Compute RQ2 candidate and deployed coverage. |
| `src/rq1_certificate_check.py`, `src/rq1_full_tightness.py` | Evaluate behavior preservation and the relation `1 - F = 3 det(rho_q)`. |
| `src/rq1_forced_monitor_figure.py` | Write the RQ1 results per location and draw the entanglement-disturbance figure. |
| `src/rq2_regression.py` | Fit the two RQ2 fractional-logit models. |
| `src/mutation.py`, `src/rq3_manifest.py` | Define and validate the RQ3 mutations. |
| `src/rq3_realexec_eval.py` | Build the QMon deployment plans and evaluate the separately executed assertion checkpoints and MQT. |
| `src/mqt_diagnostics.py` | Split MQT flags into state mismatches and unevaluable outcomes. |
| `src/multi_mutation_realexec_eval.py` | Evaluate the separately executed checkpoints with one, two, and three simultaneous mutations. |
| `src/rq3_detection_dataset.py` | Collect the plans, mutants, and stored outcomes into the input of the RQ3 detection experiments. |
| `src/rq3_two_read_checkpoint.py` | Build QMon batch circuits with first and second reads on a circuit under test and decide every read. |
| `src/rq3_trajectory_sampler.py` | Sample the joint outcomes of a batch circuit shot by shot. |
| `src/rq3_two_read_run.py`, `src/rq3_two_read_tables.py` | Run QMon on the single- and multi-fault populations and compute the RQ3 tables. |
| `src/rq3_matched_batch.py` | Run the three assertion methods at QMon's deployed checkpoints and batches. |
| `src/rq4_noise_model.py`, `src/rq4_noise_circuits.py`, `src/rq4_noise_tests.py` | Noise channels, circuits of the four RQ4 configurations, and calibration-based tests. |
| `src/rq4_noise_run.py`, `src/rq4_noise_tables.py`, `src/rq4_small_angle.py` | Run the noise evaluation and the small-angle sweep and compute their tables. |
| `src/qmax_sensitivity.py`, `src/rq2_from_qmax.py` | Evaluate and summarize the RQ2 `Qmax` sweep. |
| `src/scalability_v2.py`, `src/larger_circuit_structural_sweep.py` | Analyze MPS selection and structural overhead on the 144 larger circuits. |

The Markdown files under `protocols/` give the exact protocol
for each reported experiment.

## Environment

The final environment used Python 3.12.13. Create a clean environment with:

```bash
conda create -n qmon2 python=3.12 -y
conda activate qmon2
python -m pip install -r requirements.txt
```

`requirements.txt` pins the packages from the final Linux x86_64 environment.
PuLP constructs the packing problem. Set `QMON_MILP_SOLVER=gurobi` and provide
a valid Gurobi license to reproduce the stored deployment plans; CBC is
sufficient for the test suite and small examples. These modules use sibling
imports, so the commands set `PYTHONPATH=src`.

## Tests

```bash
QMON_MILP_SOLVER=cbc PYTHONPATH=src \
  python -m unittest discover -s tests -p "test_*.py"
```

The tests cover circuit construction, replay, batch planning, RQ1 and RQ2
calculations, mutation identity, all baseline interfaces, RQ3 aggregation,
the QMon checkpoint with both reads, the assertions at identical checkpoints
and batches, the noise evaluation, and the 144-circuit structural sweep. They
also check input paths after copying the project to a different directory and
starting it from the project root, `src/`, or an external working directory.

## Planning Procedure

The reported plans use deterministic first-fit decreasing (FFD). For a plan
with more than one batch and at most 120 monitor groups, one feasibility ILP
checks whether the same groups fit in one fewer batch. If it succeeds, that
plan is used.

The main RQ1, RQ2, and RQ3 experiments use `Qmax=24` and a 600-second limit
for the ILP. The separate larger-circuit structural sweep uses `Qmax` in
`{60, 70, 80, 90, 100}` and a 120-second limit.

## Results

Check the result files against `results/SHA256SUMS`:

```bash
shasum -a 256 -c results/SHA256SUMS
```

The table commands below write `tables.json` and `tables.txt` into the result
directory they read.

### RQ1 and RQ2

`results/core/summary.json` contains the compact RQ1, RQ2, RQ2 regression,
and `Qmax` summaries. `results/core/coverage.csv` contains one
RQ2 row for each of the 310 circuits, and
`results/core/rq2_regression.json` contains the fitted regression results.

`results/core/rq1_forced_monitor.csv.gz` contains one row for each of the
56,386 forced-monitor locations of RQ1: the determinant `det(rho_q)`, the
state infidelity after the second replay, and the law residual. All 56,386
locations are exact evaluations; none violates the law, and the maximum
absolute residual in the file is `3.17e-13`.
`results/figures/figure_metadata.json` stores these counts.
`protocols/RQ1_FULL_TIGHTNESS_PROTOCOL.md` describes the forced
monitor, the evaluation, the stored values, and the commands.

Redraw the RQ1 figure and rewrite its metadata from the rows:

```bash
PYTHONPATH=src python src/rq1_forced_monitor_figure.py figure
```

Inspect the principal RQ1 and RQ2 command-line options without starting an
experiment:

```bash
PYTHONPATH=src python src/rq1_certificate_check.py --help
PYTHONPATH=src python src/rq1_full_tightness.py --help
PYTHONPATH=src python src/qmax_sensitivity.py --help
PYTHONPATH=src python src/rq2_from_qmax.py --help
PYTHONPATH=src python src/rq2_regression.py --help
```

### RQ3

`protocols/RQ3_PROTOCOL.md` describes the experiment. Of the 3,570 mutants,
2,860 change the final output distribution and 2,217 of these are
candidate-covered.

#### QMon

Every deployed mid-circuit checkpoint has a first read in the computational
basis, a reset, a replay of its backward causal cone with the gates and
parameters of the circuit under test, the basis rotation `U_q^dagger`, a
second read, a reset of the target and of the replay ancillas, and a second
replay. Eligible final readouts are tested once, in the first batch.
`results/rq3_two_read/` contains:

- `single_fault_records.jsonl.gz`: one record per correct circuit and mutant
  with the counts and flags of every read and the decision (output-equivalent
  mutants: status alone);
- `multi_fault_records.jsonl.gz`: the same for the variants with one, two, and
  three simultaneous faults;
- `cupy_evolved_samples.json`: the stored samples whose state vectors were
  evolved with CuPy instead of Qiskit Aer;
- `tables.json`, `tables.txt`: detection, candidate-covered detection,
  localization precision and false alarms of QMon and of the separately
  executed assertions and MQT, the QMon miss analysis, and detection and
  localization with simultaneous faults.

Recompute the tables from the records, and check the records: seeds, expected
probabilities, flags, and decisions are recomputed from the plans and the
stored counts:

```bash
PYTHONPATH=src python src/rq3_two_read_tables.py
PYTHONPATH=src python src/rq3_two_read_run.py check \
  results/rq3_two_read/single_fault_records.jsonl.gz \
  results/rq3_two_read/multi_fault_records.jsonl.gz
```

Execute the correct circuit and the mutants of one circuit:

```bash
PYTHONPATH=src python src/rq3_two_read_run.py run --population single \
  --circuit dj_indep_qiskit_3.qasm \
  --output outputs/rq3_two_read/single/dj_indep_qiskit_3.qasm.jsonl.gz
```

`protocols/RQ3_TWO_READ_PROTOCOL.md` gives the procedure, the record format,
and the commands for all circuits.

#### Assertions and MQT on separately executed checkpoints

`results/rq3/rq3_mutant.pkl` contains all 3,570 mutation records and
`results/rq3/rq3_falsealarm.pkl` contains all 238 unmutated circuits. They
hold the QMon deployment plans and the results of the statistical, projection,
and dynamic-ancilla assertions and of MQT, with every checkpoint executed in
its own circuit prefix (`src/rq3_realexec_eval.py`).
`src/rq3_detection_dataset.py` collects the plans, the mutants, and these
outcomes into `inputs/rq3_detection_dataset.json.gz`:

```bash
PYTHONPATH=src python src/rq3_detection_dataset.py
```

Regenerate the MQT outcome counts into `outputs/rq3/`. The program creates
the output directory when needed:

```bash
PYTHONPATH=src python src/mqt_diagnostics.py \
  results/rq3/rq3_mutant.pkl outputs/rq3/mqt_diagnostics.json
```

The retained MQT diagnostics contain 2,860 complete non-output-equivalent
records: 534 evaluated state mismatches, 1,154 unevaluable or refusal outcomes,
and 1,688 combined flags. Their five-seed rates are respectively
`18.7 +/- 6.8%`, `40.4 +/- 6.6%`, and `59.2 +/- 6.2%`.

#### Assertions at identical checkpoints and batches

`src/rq3_matched_batch.py` inserts the statistical, projection, and
dynamic-ancilla assertions at QMon's deployed checkpoints and executes them in
QMon's batches. `results/rq3_matched_batch/records.jsonl.gz` holds one record
per correct circuit and mutant with the counts of every checkpoint;
`tables.json` and `tables.txt` hold detection, localization precision, false
alarms, missed mutants, planned runs, and extra qubits. Recompute the tables
from the records, or execute one circuit:

```bash
PYTHONPATH=src python src/rq3_matched_batch.py tables
PYTHONPATH=src python src/rq3_matched_batch.py run \
  --circuit bv_indep_qiskit_3.qasm --output-dir outputs/rq3_matched_batch
```

See `protocols/RQ3_MATCHED_BATCH_PROTOCOL.md`.

### RQ4

`results/rq4_noise/` holds the noise evaluation of QMon and the three
assertion methods on the 100 circuits of `inputs/rq4_circuits.txt` at noise
scales 0, 0.25, 0.5, 1, and 2. `results/rq4_small_angle/` holds the
small-angle and phase-fault sweep on the 14 circuits of
`inputs/rq4_small_angle_circuits.txt`. Each directory contains:

- `config.json`: circuits, samples, noise scales, shots, seed, noise
  parameters, second-read unitaries, and dynamic-ancilla templates of the run;
- `records_<method>.jsonl.gz` for `qmon`, `statistical`, `projection`, and
  `dynamic_ancilla`: one execution record per circuit and scale with the
  calibration and test counts of every read and the flag of every test;
- `index.json`: SHA-256 of every record and record file;
- `tables.json`, `tables.txt`: detection, false alarms, paired comparisons,
  and usable trials per read; for the sweep, detected variants per fault type
  and size.

Recompute the flags from the stored counts and the tables from the records:

```bash
for m in qmon statistical projection dynamic_ancilla; do
  PYTHONPATH=src python src/rq4_noise_run.py check --directory results/rq4_noise --method $m
done
PYTHONPATH=src python src/rq4_noise_run.py check --directory results/rq4_small_angle
PYTHONPATH=src python src/rq4_noise_tables.py results/rq4_noise
PYTHONPATH=src python src/rq4_noise_tables.py results/rq4_small_angle
```

Execute one circuit at one noise scale:

```bash
PYTHONPATH=src python src/rq4_noise_run.py run --config results/rq4_noise/config.json \
  --circuit wstate_indep_qiskit_3.qasm --scale 1 --output outputs/rq4_noise/records
```

`protocols/RQ4_NOISE_PROTOCOL.md` gives the noise model, the four
configurations, the tests, the record format, and the commands.

### Larger Circuits

`results/larger_circuits/larger_circuits_144.jsonl` contains the 144 retained
MPS selection records. `larger_circuits_144_plot.csv` is the compact plotting
table, `manifest.json` lists every retained case and checksum,
`structural_costs.json.gz` holds the monitor-group costs of the five records
without stored instrumentation data, and `structural_summary.json` records
the reported selection and `Qmax` planning statistics.

Check the exact 144-record input with:

```bash
PYTHONPATH=src python src/larger_circuit_structural_sweep.py inventory \
  --source-artifact results/larger_circuits/larger_circuits_144.jsonl
```

Regenerate `results/larger_circuits/structural_summary.json` in place. The
operation count of a plan includes both reads and both replays of every
deployed group:

```bash
QMON_MILP_SOLVER=gurobi PYTHONPATH=src \
  python src/larger_circuit_structural_sweep.py summary \
  --source-artifact results/larger_circuits/larger_circuits_144.jsonl \
  --costs results/larger_circuits/structural_costs.json.gz \
  --summary results/larger_circuits/structural_summary.json
```

The structural sweep reads these precomputed node-selection records. It does
not rerun MPS selection and does not execute monitored circuits. See
`protocols/scalability_v2_protocol.md` and
`PYTHONPATH=src python src/larger_circuit_structural_sweep.py --help` for the
per-record and aggregation commands.

### Figures

`results/figures/` contains PDF and PNG versions of the RQ1
entanglement-disturbance plot and of the plot of MPS selection time and bond
dimension of the 144 larger circuits.
`figure_metadata.json` records the plotted sample counts and source-data
checksums.

## Data Source

The circuits are derived from [MQT Bench](https://www.cda.cit.tum.de/mqtbench/)
and decomposed to the one- and two-qubit basis used by the experiments.
