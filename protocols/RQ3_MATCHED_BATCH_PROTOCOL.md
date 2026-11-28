# RQ3: assertions at identical checkpoints and batches

## Scope

The second comparison of RQ3 executes statistical, projection and
dynamic-ancilla assertions at QMon's deployed checkpoints, in QMon's batches.
`inputs/rq3_detection_dataset.json.gz` provides the QMon plan and the mutants
of each of the 238 circuits. The samples are the original circuits (`correct`)
and the 2,860 mutants that are not output-equivalent (2,217 candidate-covered).

## Procedure

- The checkpoints of a circuit are the deployed mid-circuit checkpoints of its
  QMon plan and the eligible final readouts. A batch contains the checkpoints
  of the same QMon batch; final readouts are in batch 0.
- `MatchedPlan` checks the plan and QASM checksums, the checkpoint counts and
  `Qmax=24`, and computes the expected state of every checkpoint from the
  original circuit.
- The assertions of a batch are inserted into one circuit, each after its
  gate, with one classical bit per checkpoint; every shot executes all
  assertions of the batch.
  1. Statistical assertion: a computational-basis measurement of the
     checkpoint qubit; the circuit continues without reset or replay.
  2. Projection assertion: the pytket `ProjectorAssertionBox` of the expected
     state: basis rotation, measurement and inverse rotation on the qubit.
  3. Dynamic-ancilla assertion: the assertion circuit of `src/baseline_liu.py`
     with one ancilla, which is measured and reset after every assertion.
- Every batch of every sample is executed with 8,192 shots on the Qiskit Aer
  statevector simulator without noise. The simulator seed is derived from the
  circuit name, the sample, the method and the batch index.

## Decisions

- Statistical assertion: for a deterministic expected outcome, any other
  outcome flags the checkpoint. Otherwise Pearson's chi-square test (exact
  two-sided binomial test when an expected count is below 5) flags it when
  `p < 0.01 / K`; `K` is the number of checkpoints of the circuit: deployed
  mid-circuit checkpoints and eligible final readouts.
- Projection and dynamic-ancilla assertions: a failed assertion in at least
  one shot flags the checkpoint.
- A sample is detected when at least one checkpoint is flagged. Localization
  precision is `1/|cone|` when the changed gate is in the backward causal cone
  of the first flagged checkpoint, in (gate, qubit) order, and 0 otherwise.

## Records and tables

`results/rq3_matched_batch/records.jsonl.gz` has one JSON object per sample:

    {"circuit", "sample": "correct" | mutant id, "shots",
     "mutation_seed", "changed_gate", "candidate_covered",
     "checkpoints": [[[gate, qubit], ...] per batch],
     "methods": {"statistical" | "projection" | "dynamic_ancilla": {
         "batches": [{"batch", "seed", "count1": [per checkpoint]}],
         "flagged_nodes", "detected", "first_flagged", "loc_hit",
         "loc_precision", "peak_extra_qubits"}}}

`count1` is the number of shots with outcome 1, in the order of `checkpoints`;
for projection and dynamic-ancilla assertions outcome 1 is a failed assertion.
`tables.json` and `tables.txt` hold, per method: detection (mean and sample
standard deviation of the five per-seed rates, with pooled counts),
localization precision (per-seed mean over the detected mutants, then mean and
sample standard deviation over the seeds), false alarms, missed mutants,
planned runs per circuit (QMon batches; in the first comparison, candidate
checkpoints for the assertions) and extra qubits (largest number over the
batches of a circuit).

## Commands

```bash
export PYTHONPATH=src
python -m unittest discover -s tests -p test_rq3_matched_batch.py
while read name; do
  python src/rq3_matched_batch.py run --circuit "$name.qasm" --output-dir outputs/rq3_matched_batch
done < inputs/rq3_circuits.txt
python src/rq3_matched_batch.py merge --input-dir outputs/rq3_matched_batch
python src/rq3_matched_batch.py tables
```

`run` writes `outputs/rq3_matched_batch/<circuit>.jsonl.gz`. `merge` needs the files of all 238
circuits and joins them into `results/rq3_matched_batch/records.jsonl.gz`.
`tables` reads that file and writes `tables.json` and `tables.txt` next to it.
