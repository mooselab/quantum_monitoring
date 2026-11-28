# RQ1 disturbance-law analysis

## Scope

`src/rq1_full_tightness.py` evaluates every acted gate-qubit location in the
310 circuits listed by `inputs/certified_circuits.txt`. No circuits or
locations are sampled.

Measurements, resets, barriers, delays, snapshots, and save directives do not
create analysis locations. A two-qubit instruction contributes one location
for each acted qubit.

## Quantity evaluated

After each eligible source instruction, the state is reshaped across the
selected qubit versus the rest of the system. The analysis computes
`det(rho_q)` from the two Schmidt amplitudes, inserts one forced QMon
monitor at that location, and calculates the fidelity with the
unmonitored final state after tracing out monitor ancillas.

The forced monitor has both reads. The first read measures the qubit in the
computational basis; the qubit is reset and its backward causal cone is
replayed. A basis rotation then maps the principal eigenvector of
`rho_q` to `|0>`, the second read measures the qubit, the qubit and the
replay ancillas are reset, and the same cone is replayed again. The replay
holds every gate of the cone once, in circuit order. The fidelity is
evaluated after the second replay.

For a pure state, unitary source circuit, and one monitor, the evaluated law
is

```text
1 - F = 3 det(rho_q).
```

A result satisfies the law when the absolute residual is at most `1e-12`.

## Evaluation

The fidelity is computed exactly; this experiment does not use a finite
number of shots. `register_state_fidelity_to` in
`src/entanglement_disturbance.py` checks every instruction of the
forced-monitor circuit against the monitor structure, in the order in which
`force_monitor` writes the instructions, and evolves two registers: the
program register of `n` qubits, and the replay register of the monitored
qubit and its `k` replay ancillas.

1. The gates before the monitor are applied to the program register. The
   first read gives the outcome probabilities `p_b` and the states
   `|phi_b>` of the other program qubits.
2. The replay register starts in `|0...0>`. `tau` is the state of the
   monitored qubit after the second replay from `|0...0>`, with the replay
   ancillas traced out. The first replay, the basis rotation, and the second
   read are followed by a reset of the register and do not change `F`: `F`
   equals the value of the first read, reset, and replay alone.
3. For each outcome `b` and each basis state `r` of the monitored qubit,
   `|r>|phi_b>` is evolved through the remaining gates, and `a_{b,r}` is its
   overlap with the final state of the original circuit. The fidelity is
   `F = sum_b p_b sum_{r,s} tau_rs a_{b,r} conj(a_{b,s})`.

The largest state vector has `max(2^n, 2^(k+1))` amplitudes.
`exact_state_fidelity_to` enumerates every measurement and reset branch on
all `n + k` qubits; `tests/test_rq1_full_tightness.py` compares the two
functions on small circuits and checks that the basis rotation maps the
principal eigenvector of `rho_q` to `|0>`.

## Limits and status accounting

`--max-statevector-qubits` (default 20) bounds the larger of the two
registers, and `--circuit-timeout-seconds` (default 21600) bounds one
circuit. Every attempted location is classified as successful, a law
violation, a resource limit, a timeout, unsupported, or an execution error.
In the 310 circuits the program register has at most 14 qubits and a
forced-monitor circuit at most 27.

## Stored values

`results/core/rq1_forced_monitor.csv.gz` has one row for each of the 56,386
locations, sorted by circuit, gate, and qubit: `circuit`, `gate`,
`gate_name`, `qubit`, `instrumented_qubits` (`n + k`), `det_rho`,
`infidelity` (`1 - F`), and `residual` (`|infidelity - 3 det_rho|`).
Every location is a successful exact evaluation. No location violates the
law; the maximum absolute residual in the file is `3.17e-13`. `det_rho` is
at most `1e-12` at 22,332 locations and larger at 34,054.

`results/figures/fig_entanglement_disturbance.pdf` and its PNG version show
the infidelity against `det_rho` for all rows. The `rq1` entry of
`results/figures/figure_metadata.json` records the counts, the maximum
residual, and the checksum of the rows file. The `rq1` entry of
`results/core/summary.json` holds the selection results of
`src/rq1_certificate_check.py`.

## Commands

Part `i` of 310 is circuit `i` of `inputs/certified_circuits.txt`.

```bash
for i in $(seq 0 309); do
  PYTHONPATH=src python src/rq1_full_tightness.py run \
    --output outputs/rq1/part_$(printf %03d $i).json \
    --shard-index $i --shard-count 310
done
PYTHONPATH=src python src/rq1_full_tightness.py merge \
  --output outputs/rq1/rq1_full_tightness.json outputs/rq1/part_*.json
PYTHONPATH=src python src/rq1_full_tightness.py aggregate \
  outputs/rq1/rq1_full_tightness.json \
  --output outputs/rq1/rq1_full_tightness_aggregate.json
PYTHONPATH=src python src/rq1_full_tightness.py validate \
  outputs/rq1/rq1_full_tightness.json --require-full-corpus
```

`merge`, `aggregate`, and `validate` recompute every location from the QASM
files and stop at any difference. All commands of one run use the same
source files, package versions, and interpreter.

Write the rows file from the merged run, then the figure and its metadata
from the rows file:

```bash
PYTHONPATH=src python src/rq1_forced_monitor_figure.py records \
  outputs/rq1/rq1_full_tightness.json
PYTHONPATH=src python src/rq1_forced_monitor_figure.py figure
```

Run the focused tests with:

```bash
QMON_MILP_SOLVER=cbc PYTHONPATH=src \
  python -m unittest discover -s tests -p "test_rq1_full_tightness.py"
QMON_MILP_SOLVER=cbc PYTHONPATH=src \
  python -m unittest discover -s tests -p "test_rq1_forced_monitor_figure.py"
```
