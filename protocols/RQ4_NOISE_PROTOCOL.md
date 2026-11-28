# RQ4: noise evaluation and small-angle sweep

## Scope

Detection and false alarms of QMon and three assertion methods under simulated noise at scales 0,
0.25, 0.5, 1 and 2. All methods test the deployed checkpoints of the stored plan.
- Noise evaluation: the 100 circuits of `inputs/rq4_circuits.txt`, whose deployment plan has one
  batch and whose QMon batch uses at most 12 qubits. Samples are their 1,373 mutants that change
  the output (762 candidate-covered) from `inputs/rq3_detection_dataset.json.gz`.
- Small-angle sweep: the 14 circuits of `inputs/rq4_small_angle_circuits.txt` with 504 parameter
  and phase faults.

## Noise model

`inputs/rq4_noise_profile.json` holds the medians of the FakeMontrealV2 snapshot (`snapshot_profile`
in `src/rq4_noise_model.py`): T1, T2, gate durations, depolarizing parameters, measurement duration
and assignment errors. The reset duration (1 us) and the reset X error (0.001) are constants of the
module. `python src/rq4_noise_model.py > inputs/rq4_noise_profile.json` writes the file.

A circuit is translated to `rz, sx, x, id, cx` at optimization level 0 with transpiler seed 1729,
after its barriers are removed. An instruction starts when all its qubits are available; a waiting
qubit relaxes. A gate is followed by depolarizing error and relaxation over its duration (`rz`:
none). A measurement records the outcome with the assignment error, then the qubit relaxes over
the measurement duration. A reset is followed by relaxation over its duration and the X error. At
scale s the assignment, reset and depolarizing probabilities are multiplied by s and T1, T2
divided by s; durations stay fixed. Scale 0 adds no channel.

## Configurations

| Method | Executions per circuit | Circuit |
|---|---|---|
| `qmon` | one batch | first read, reset and replay of every mid-circuit checkpoint; second read after U_q^dagger, reset of the target and replay ancillas, second replay; final readouts once. Replay uses the gates and parameters of the circuit under test. |
| `statistical` | one prefix per checkpoint | the circuit under test up to the checkpoint, then a measurement |
| `projection` | one batch | a projection assertion at every checkpoint |
| `dynamic_ancilla` | one batch | a dynamic-ancilla assertion at every checkpoint; one ancilla, measured and reset after each; templates resynthesized at level 3 (KAK), checked for the same unitary and for a CX count that does not increase |

## Shots, seeds and tests

Every execution of the original circuit gets 32,768 calibration shots, every test execution 8,192
shots. Per circuit, scale and method there are 20 correct-circuit tests and one test per mutant or
variant. Simulator seeds are `_seed32(BASE_SEED, circuit, scale, label, mode, tag, execution index)`
(`src/rq3_realexec_eval.py`); the tag is `calibration` or the sample id (`correct_00` to
`correct_19`, mutant or variant id); `BASE_SEED` and `SEED_LABELS` are in `src/rq4_noise_run.py`.

Each read of a test execution is compared with the same read of the calibration execution by a
Fisher exact test (`src/rq4_noise_tests.py`):
- `qmon`, `statistical`: counts of outcome 1 over all shots, two-sided;
- `projection`, `dynamic_ancilla`: first failures over the shots with no earlier assertion
  failure, one-sided for a higher failure rate.

A read with no calibration or test trials gives no p-value. A sample is flagged when a p-value is
below 0.01 / K, with K = 2 K_mid + K_final for QMon and K = K_mid + K_final for the assertions
(K_mid deployed mid-circuit checkpoints, K_final eligible final readouts). A sample with no flagged
read and a read without a p-value is undecided (`flag` is null). A flagged mutant is a detection and
a flagged correct-circuit test a false alarm; an undecided sample is neither.

## Small-angle sweep

`src/rq4_small_angle.py` selects three RX/RY/RZ gates per circuit from the source order: with at
least two rotations that are deployed checkpoints (final readouts included), the first and last of
these, then the last other rotation outside all deployed backward causal cones (or the last other
rotation); otherwise the first, the middle (index n // 2 of n) and the last rotation. Each site gets
parameter faults +delta and -delta for delta in 0.02, 0.05, 0.1, 0.2, 0.5 rad, and RX/RY sites get
phase faults Rz(delta) R(theta) for delta in 0.2, 0.5. Noise model, shots and tests are as above.

## Files

`results/rq4_noise/` and `results/rq4_small_angle/` contain:
- `config.json`: circuits, scales, shots, seed, noise profile, samples of every circuit,
  second-read unitaries and dynamic-ancilla templates: per circuit, sets `{"scales", "templates"}`
  with one template per checkpoint, each instruction as `[name, parameters, qubits, bits]`;
- `records_<method>.jsonl.gz`: one record per circuit and scale:
  `{"circuit", "scale", "method", "family_size", "executions": [{"nodes", "reads", "qubits"}],
  "calibration": [{"seed", "shots", "count", "trials"}], "tests": [{"sample", "executions",
  "flag"}]}`; `count` and `trials` have one entry per node: outcomes 1 and shots, or first failures
  and shots with no earlier failure; `reads` (QMon) is `first`, `second` or `final`;
- `index.json`: SHA-256 of every record line and file;
- `tables.json`, `tables.txt`: output of `src/rq4_noise_tables.py`.

## Commands

```bash
export PYTHONPATH=src
python src/rq4_noise_run.py prepare --population mutants --output outputs/rq4_noise/config.json
while read circuit; do
  for scale in 0 0.25 0.5 1 2; do
    python src/rq4_noise_run.py run --config outputs/rq4_noise/config.json \
      --circuit "$circuit" --scale $scale --output outputs/rq4_noise/records
  done
done < inputs/rq4_circuits.txt
python src/rq4_noise_run.py aggregate --config outputs/rq4_noise/config.json \
  --records outputs/rq4_noise/records --output outputs/rq4_noise
python src/rq4_noise_run.py check --directory outputs/rq4_noise
python src/rq4_noise_tables.py outputs/rq4_noise
# stored results and tests
for method in qmon statistical projection dynamic_ancilla; do
  python src/rq4_noise_run.py check --directory results/rq4_noise --method $method
done
python src/rq4_noise_run.py check --directory results/rq4_small_angle
python src/rq4_noise_tables.py results/rq4_noise
python src/rq4_noise_tables.py results/rq4_small_angle
python -m unittest discover -s tests -p "test_rq4_*.py"
```

`--population small_angle` prepares the sweep on the circuits of
`inputs/rq4_small_angle_circuits.txt`. `aggregate` needs the records of every circuit and
scale. `prepare` writes one template set per circuit; `run` uses the set of its configuration that
lists the noise scale. The stored configurations (`run --config results/rq4_noise/config.json`) have
two template sets for different scales for 18 of the 100 circuits and 4 of the 14 sweep circuits;
the sets differ in `rz` gates and have equal unitaries up to global phase.
