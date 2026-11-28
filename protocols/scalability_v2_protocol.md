# Larger-circuit scalability analysis

## Retained data set

The replication package contains exactly 144 larger circuits with 15 to 50
qubits. Their complete records are in
`results/larger_circuits/larger_circuits_144.jsonl`; the compact plotting data
are in `larger_circuits_144_plot.csv`, and `manifest.json` lists all retained
cases and checksums. `structural_summary.json` records the reported selection
and structural-planning statistics in machine-readable form.

No additional generated circuits or unsuccessful source-generation attempts
are included. The 144 records are therefore the full retained data set for
this analysis, not a second circuit corpus competing with the 310-circuit
RQ1/RQ2 data set.

## Candidate-selection measurements

For each retained circuit, `scalability_v2.py` records:

- actual circuit width;
- MPS candidate-selection time;
- peak resident memory when available;
- maximum observed MPS bond dimension;
- selected gate-qubit locations and their causal-cone structure; and
- terminal selection and instrumentation status.

Candidate selection uses the same second Schmidt amplitude threshold as the
main QMon analysis. Figure 5 plots all 144 retained records; five completed
candidate selection but reached the later instrumentation time limit, so
they remain valid observations for selection time and bond dimension.

## Structural planning sweep

`larger_circuit_structural_sweep.py` evaluates the stored monitor structure at
`Qmax` values 60, 70, 80, 90, and 100. It does not rerun MPS selection and
does not execute monitored circuits. The group costs of the five records
without stored instrumentation data are in
`results/larger_circuits/structural_costs.json.gz`.

Monitor groups are packed with deterministic FFD followed, for plans with
more than one batch and at most 120 groups, by one ILP feasibility check for
one fewer batch with a 120-second limit. The plan uses the improved packing
when that check succeeds. The `summary` command skips the check when the FFD
batch count equals the Martello-Toth L2 lower bound on the number of batches.

For each budget, the summary reports:

- fully deployable circuits;
- pooled selected-group and selected-location coverage;
- batch-count mean, median, 75th percentile, and maximum; and
- planned counted-operation multiplier.

The reported 75th percentile uses the nearest-rank definition. With 144
circuits, it is the 108th value after sorting in ascending order.

Each deployed monitor group has two reads and two replays of its union cone.
For one circuit, let `m` be the number of original unitary instructions, `B`
the number of planned batches, `G` the sum over the deployed groups of each
group's union-cone gate count, `E` the number of deployed gate-qubit
locations, and `N_reset` the sum of the deployed groups' ancilla demands. The
multiplier is

```text
(B*m + 2*G + 5*E + N_reset) / m.
```

The `2*G` term counts both replays. The `5*E` term counts one basis rotation,
two measurements, and two resets per deployed location. `N_reset` counts the
resets of the replay ancillas before the second replay. Source measurements,
resets, barriers, and other directives are not included in `m`.

The operation counts inside the instrumentation blocks of
`larger_circuits_144.jsonl` count one read and one replay per group. The
`summary` command computes the counts above from the group costs.

## Validation and output

The inventory command checks that the retained file contains exactly 144
unique cases with the expected families and file checksum:

```bash
PYTHONPATH=src python src/larger_circuit_structural_sweep.py inventory \
  --source-artifact results/larger_circuits/larger_circuits_144.jsonl
```

The `summary` command recomputes the `structural_planning` block of
`results/larger_circuits/structural_summary.json` from the stored group costs
and prints one line per `Qmax`. Its ILP check uses the solver selected by
`QMON_MILP_SOLVER`; the stored summary is regenerated with Gurobi:

```bash
QMON_MILP_SOLVER=gurobi PYTHONPATH=src \
  python src/larger_circuit_structural_sweep.py summary \
  --source-artifact results/larger_circuits/larger_circuits_144.jsonl \
  --costs results/larger_circuits/structural_costs.json.gz \
  --summary results/larger_circuits/structural_summary.json
```

The `costs` command rebuilds `structural_costs.json.gz` from the source
circuits and the stored selections of the five records:

```bash
PYTHONPATH=src python src/larger_circuit_structural_sweep.py costs \
  --source-artifact results/larger_circuits/larger_circuits_144.jsonl \
  --output results/larger_circuits/structural_costs.json.gz
```

Use `PYTHONPATH=src python src/larger_circuit_structural_sweep.py --help` for
the per-record and aggregation commands. The plotted figure is available as
`results/figures/fig_scalability_mps.pdf` and PNG; its metadata are in
`results/figures/figure_metadata.json`.

Run focused tests with:

```bash
QMON_MILP_SOLVER=cbc PYTHONPATH=src \
  python -m unittest discover -s tests -p "test_scalability_v2.py"
QMON_MILP_SOLVER=cbc PYTHONPATH=src \
  python -m unittest discover -s tests -p "test_larger_circuit_structural_sweep.py"
```

The two tests that rerun the ILP check on the stored records use Gurobi and
are skipped when `gurobipy` is not installed.
