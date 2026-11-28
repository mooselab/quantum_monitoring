# RQ3 detection with first and second reads

## Scope

`src/rq3_two_read_run.py` executes QMon on the 238 RQ3 circuits with 8,192
noise-free shots per batch, for two populations:

- single-fault: the correct circuit and its 15 mutants (3,570 mutants; the
  710 output-equivalent ones get a record without execution);
- multi-fault: the correct circuit and 15 variants. For each of the five
  seeds, the variant with f = 1, 2 or 3 faults has the seed's first f mutations.

`inputs/rq3_detection_dataset.json.gz` (built by `src/rq3_detection_dataset.py`)
holds the stored QMon deployment plans (Qmax = 24), the mutants with their
coverage, and the stored outcomes of the separate-checkpoint assertions and
of MQT. The `grouped_monitor_channel` text of a plan describes the first
read, reset and replay of a monitor group.
`inputs/rq3_multi_fault_dataset.json.gz` holds, per variant, its seed,
mutants, output equivalence, fault coverage and stored outcomes.

## Procedure

1. Plan. Checkpoints, expected probabilities, backward causal cones and
   batches come from the stored plan of the original circuit. The reduced
   state of each mid-circuit checkpoint has purity at least 1 - 1e-9; with
   its leading eigenvector (a, b), U_q = [[a, -b*], [b, a*]].
2. Batch circuit. The circuit under test (CUT) runs with, after each
   monitored gate of the batch: first read in the computational basis, reset,
   replay of the backward causal cone with the CUT's gates and parameters,
   U_q^dagger, second read, reset of the target and of the group's replay
   ancillas, and a second replay. Eligible final readouts are the CUT's own
   final measurements in the first batch.
3. Execution. `src/rq3_trajectory_sampler.py` samples all reads of a batch
   jointly, shot by shot, with Qiskit Aer state-vector evolution. The
   samples listed in `results/rq3_two_read/cupy_evolved_samples.json` (90
   single-fault, 222 multi-fault) were evolved with CuPy, some batches with
   gate fusion (consecutive gates on at most four qubits multiplied into one
   matrix); a rerun with this sampler can give other shot tables for them.
   The batch seed is `_seed32(circuit, tag, *BATCH_SEED_LABELS, batch)`
   (`src/rq3_realexec_eval.py`, `src/rq3_two_read_checkpoint.py`). The tag is
   `CORRECT_TAG` for the correct circuit, `MUTANT_TAG` for a mutant and for a
   one-fault variant, and `VARIANT_TAG` for a variant with two or three
   faults (`src/rq3_two_read_run.py`).
4. Decision. The family has K = 2 K_mid + K_final reads and alpha = 0.01. A
   first read or final readout flags when the exact two-sided binomial
   p-value against the expected probability is below alpha / K; with a
   deterministic expected outcome (p1 < 1e-12 or p1 > 1 - 1e-12) it flags on
   any contrary outcome. A second read flags on any outcome 1. A sample is
   detected when a read flags. The suspect gates are the backward causal cone
   of the earliest flagged checkpoint in (gate, qubit) order; localization
   precision is the number of changed gates in the cone divided by |cone|.
5. Multi-fault localization. A fault is covered when its gate lies in the
   cone of a tested checkpoint. `loc_any`: the earliest flagged cone contains
   a fault. `loc_all`: the flagged cones together contain every fault.

## Records

`results/rq3_two_read/single_fault_records.jsonl.gz` and
`multi_fault_records.jsonl.gz` hold one JSON object per sample; each file is
the concatenation of the per-circuit files in name order.

    circuit, sample      sample is "correct", a mutant id or a variant id
    status               "complete", "output-equivalent" or "incomplete"
    changed_gates        instruction indices that differ from the original circuit
    family_size, alpha_read
    batches              [{batch, seed, qubits (batch width), shot_table_sha256}]
    reads                [{node: [gate, qubit], read: "first" | "second" | "final",
                           batch, p1_expected, count1, shots, flag}]
    detected, first_flagged, suspect_gates, loc_hit, loc_precision
    covered_faults, loc_any, loc_all      multi-fault variants

`shot_table_sha256` is the SHA-256 of, for each read in order (mid-circuit
reads in circuit order, then final readouts), its ASCII label (`gate:qubit:z`
first read, `gate:qubit:a` second read, `gate:qubit` final readout) followed
by `numpy.packbits` of its per-shot outcomes.
`check` recomputes `p1_expected` from the original circuit within 1e-12; the
stored values of one checkpoint differ by up to 3e-15 between records.
`cupy_evolved_samples.json` lists the samples of step 3 with their numbers of
batches and of batches with gate fusion; no command reads it.
`src/rq3_two_read_tables.py` writes `tables.json` and `tables.txt`: single-fault
detection, localization and false alarms of QMon and of the stored outcomes,
the QMon miss analysis, and detection and localization with one, two and
three faults on the non-output-equivalent variants whose stored outcomes are
complete. Any-fault localization is over the detected variants with a covered
fault, all-fault localization over those whose faults are all covered.

## Commands

```bash
export PYTHONPATH=src
python src/rq3_detection_dataset.py
for p in single multi; do
  while read c; do python src/rq3_two_read_run.py run --population $p \
    --circuit "$c.qasm" --output "outputs/rq3_two_read/$p/$c.qasm.jsonl.gz"; done < inputs/rq3_circuits.txt
  (export LC_ALL=C; cat outputs/rq3_two_read/$p/*.jsonl.gz > results/rq3_two_read/${p}_fault_records.jsonl.gz)
  python src/rq3_two_read_run.py check results/rq3_two_read/${p}_fault_records.jsonl.gz
done
python src/rq3_two_read_tables.py
python -m unittest discover -s tests -p "test_rq3_t*.py"
```
