# RQ3 mutation experiment

## Population

RQ3 uses the 238 circuits in `inputs/rq3_circuits.txt` and `Qmax=24`.
`inputs/rq3_single_error_manifest.json` defines five seeds and three single-gate
mutations per circuit and seed, for 3,570 fixed mutation records. The mutated
instruction is drawn from circuits with at least three eligible one- or
two-qubit unitary instructions. Of the 3,570 mutations, 2,860 change the final
measured-output distribution and 710 are output-equivalent.

The mutation file stores each replacement explicitly. Validation replays
those replacements and checks the QASM contents, mutation identity, output
distance, and equivalence label.

## Methods

- QMon: every deployed mid-circuit checkpoint has a first read, reset and
  replay, then a second read, reset and replay; eligible final readouts are
  tested once (`RQ3_TWO_READ_PROTOCOL.md`);
- statistical assertions;
- projection assertions;
- dynamic-ancilla assertions; and
- the MQT debugger.

Checkpoints, expected states, backward causal cones, and batches are computed
from the original circuit and kept for the correct circuit and every mutant.
Each assertion checkpoint concerns one qubit: a Z marginal, a rank-one
projector, a one-qubit assertion ancilla, or MQT `assert-eq q[k]`.

## Comparisons

First comparison. QMon uses its deployed checkpoints and batches. The three
assertion methods use every numerical candidate of the original circuit as a
checkpoint. Each checkpoint has its own run with 8,192 shots: the prefix of
the circuit under test up to the checkpoint, followed by the assertion. MQT
uses the candidates whose assertion is evaluated and passes on the original
circuit. On a mutant, an assertion or MQT scan follows the gate order and
stops at the first flag. Its checkpoints whose backward causal cone does not
contain the changed gate are not executed: the statistical assertion draws
its counts from the expected distribution; projection assertions,
dynamic-ancilla assertions, and MQT pass. On a correct circuit, the three
assertion methods scan every checkpoint. When the correct circuit has more
than 200 candidates, no checkpoint is executed and each is handled like a
checkpoint outside the cone. MQT has no separate run on correct circuits.
`src/rq3_realexec_eval.py` computes the plans and these outcomes. Gurobi
(`QMON_MILP_SOLVER=gurobi`) is required to reproduce the stored deployment
batch counts.

Second comparison. The three assertion methods use QMon's deployed
checkpoints and batches; the assertions of a batch run in one circuit with
8,192 shots (`RQ3_MATCHED_BATCH_PROTOCOL.md`). MQT is not included.

## Decision rules

QMon and the statistical assertion use familywise `alpha=0.01` with
Bonferroni correction over the tested reads of the circuit.

- QMon: `K = 2 K_mid + K_final` for `K_mid` deployed mid-circuit checkpoints
  and `K_final` eligible final readouts. A first read or final readout flags
  when the exact two-sided binomial p-value is below `alpha/K`. A second read
  flags on any outcome 1.
- Statistical assertion: Pearson's chi-square test, or the exact binomial
  test when an expected count is below 5, flags when `p < alpha/K`; `K` is
  the number of checkpoints of the method in that comparison.
- For QMon and the statistical assertion, a deterministic expected outcome
  (`p1 < 1e-12` or `p1 > 1 - 1e-12`) flags on any contrary outcome.
- Projection and dynamic-ancilla assertions flag when at least one shot fails.
- MQT uses a similarity threshold of 0.99. Its combined flag includes
  evaluated state mismatches and unevaluable outcomes. A timeout, tool error,
  or exhausted time budget gives no decision.

`results/rq3/mqt_diagnostics.json` stores the two MQT components and their
sum, with the mean and sample standard deviation of the five per-seed rates:
534 state mismatches (`18.7 +/- 6.8%`), 1,154 unevaluable outcomes
(`40.4 +/- 6.6%`), and 1,688 combined flags (`59.2 +/- 6.2%`).

## Scope and denominators

A mutant is candidate-covered when the changed gate lies in the backward
causal cone of at least one numerical candidate, and deployment-covered when
it lies in the cone of at least one deployed checkpoint. Of the 2,860 mutants,
2,217 are candidate-covered and 2,206 are deployment-covered; the other 11
candidate-covered mutants are deployment gaps.

Reported detection rates are the unweighted mean and sample standard
deviation of the five per-seed rates. Parenthesized fractions are pooled
counts. The suspect region is the backward causal cone of the earliest
flagged checkpoint. Localization precision is `1/|cone|` when that cone
contains the changed gate and 0 otherwise; it is averaged over the mutants
detected by the method in each seed, then over the seeds. False alarms use
one run of each of the 238 correct circuits per finite-shot method. Every
method returns a decision for all 2,860 mutants.

## Planned runs

Planned runs are counted once per circuit: the number of deployment batches
`B` for QMon and, in the first comparison, the number of checkpoints for the
assertion methods. In the second comparison every method uses `B` runs. The
mean/median/nearest-rank P75/maximum values are `30.0/1/14/853` for `B` and
`92.1/21/89/1,626` for the separately executed checkpoints. With 238
circuits, nearest-rank P75 is the 179th sorted value.
`results/rq3_matched_batch/tables.json` stores these values and the extra
qubits of each method. An assertion method uses the same extra qubits in
both comparisons.

## Files and commands

- `results/rq3/rq3_mutant.pkl` (3,570 mutants) and
  `results/rq3/rq3_falsealarm.pkl` (238 correct circuits): deployment plans
  and the assertion and MQT outcomes of the first comparison. They also hold
  `qmon` and `qmon_pernode` entries with the first read of each deployed
  checkpoint; the `qmon` batches replay the gates of the original circuit.
- `inputs/rq3_detection_dataset.json.gz`: plans, mutants, coverage, and those
  outcomes, read by the two experiments below.
- `results/rq3_two_read/`: QMon records; `tables.json` and `tables.txt` with
  the first comparison, the QMon misses, and multiple faults.
- `results/rq3_matched_batch/`: records of the second comparison;
  `tables.json` and `tables.txt` with its results, planned runs, and extra
  qubits.

```bash
export PYTHONPATH=src
python src/rq3_detection_dataset.py
python src/rq3_two_read_tables.py
python src/rq3_matched_batch.py tables
python src/mqt_diagnostics.py results/rq3/rq3_mutant.pkl \
  outputs/rq3/mqt_diagnostics.json
```

## Multiple faults

For each circuit and seed, the variant with one, two, or three faults applies
the first one, two, or three mutations of that seed. `src/rq3_two_read_run.py`
executes QMon on the variants (`--population multi`).
`inputs/rq3_multi_fault_dataset.json.gz` stores the variants and the outcomes
of the assertion methods and MQT, which
`src/multi_mutation_realexec_eval.py` evaluates on separately executed
checkpoints without stopping at the first flag. The package has no command
that rebuilds this file. Detection
uses the non-output-equivalent variants with an MQT decision: 913, 1,015, and
1,033 variants with one, two, and three faults.
`results/rq3_two_read/tables.json` stores the results.
