"""Calibration-based tests of the noise evaluation.

Every read of a test execution is compared with the same read of the
calibration execution by a Fisher exact test. QMon and statistical assertions
compare the counts of outcome 1 over all shots (two-sided). Projection and
dynamic-ancilla assertions compare first failures over the shots with no
earlier assertion failure (one-sided, increased failure rate). A sample is
flagged when a p-value is below alpha / K, with K the number of tested reads
of the circuit.
"""
from collections.abc import Mapping
from numbers import Integral

from scipy.stats import fisher_exact

ALPHA = 0.01
ASSERTIONS = ("projection", "dynamic_ancilla")


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _binomial(x, n):
    n = _integer(n, "trials")
    x = _integer(x, "successes")
    if x > n:
        raise ValueError("successes cannot exceed trials")
    return x, n


def read_counts(counts, width, bits, shots):
    """Count the outcomes of the classical bits ``bits`` in simulator counts.

    Count keys are bit strings with bit 0 as the rightmost character. Returns,
    per bit and in the order of ``bits``: "count1", the shots with outcome 1;
    "at_risk", the shots with outcome 0 on all earlier bits; "first_failures",
    the at-risk shots with outcome 1.
    """
    width = _integer(width, "width")
    shots = _integer(shots, "shots")
    bits = [_integer(bit, "bits") for bit in bits]
    if len(set(bits)) != len(bits) or any(bit >= width for bit in bits):
        raise ValueError("bits must contain distinct indices below width")
    if not isinstance(counts, Mapping):
        raise TypeError("counts must be a mapping of binary strings to integers")
    full = {}
    for key, weight in counts.items():
        if not isinstance(key, str):
            raise TypeError("count keys must be binary strings")
        key = key.replace(" ", "")
        if len(key) != width or set(key) - {"0", "1"}:
            raise ValueError("count strings must match width and contain only bits")
        full[key] = full.get(key, 0) + _integer(weight, "count")
    if sum(full.values()) != shots:
        raise ValueError("counts do not sum to shots")

    count1, risks, failures = [0] * len(bits), [0] * len(bits), [0] * len(bits)
    for key, weight in sorted(full.items()):
        if not weight:
            continue
        event = "".join(key[-1 - bit] for bit in bits)
        alive = True
        for j, bit in enumerate(event):
            value = int(bit)
            count1[j] += weight * value
            if alive:
                risks[j] += weight
                failures[j] += weight * value
            alive = alive and not value
    return {"count1": count1, "at_risk": risks, "first_failures": failures}


def tested_counts(method, observation, shots):
    """Return the ``(count, trials)`` lists that the test of ``method`` compares."""
    if method in ASSERTIONS:
        return observation["first_failures"], observation["at_risk"]
    return observation["count1"], [shots] * len(observation["count1"])


def fisher_pvalue(cal_x, cal_n, test_x, test_n, alternative="two-sided"):
    """Fisher exact p-value of test against calibration counts; "greater" tests for a higher test rate."""
    cal_x, cal_n = _binomial(cal_x, cal_n)
    test_x, test_n = _binomial(test_x, test_n)
    if not cal_n or not test_n:
        raise ValueError("Fisher inference requires two nonempty samples")
    if alternative not in ("two-sided", "greater"):
        raise ValueError("invalid Fisher alternative")
    table = [[test_x, test_n - test_x], [cal_x, cal_n - cal_x]]
    return float(fisher_exact(table, alternative=alternative).pvalue)


def any_flag(values):
    """True if a value is True; otherwise None if a value is None or there are no values; otherwise False."""
    values = list(values)
    if any(value is not None and type(value) is not bool for value in values):
        raise TypeError("decisions must be booleans or None")
    if any(value is True for value in values):
        return True
    return None if not values or any(value is None for value in values) else False


def read_pvalues(method, calibration, test):
    """P-value of every read of one execution; None for a read with no calibration or test trials.

    ``calibration`` and ``test`` are {"count": [...], "trials": [...]} with one entry per read.
    """
    alternative = "greater" if method in ASSERTIONS else "two-sided"
    if not (len(calibration["count"]) == len(calibration["trials"])
            == len(test["count"]) == len(test["trials"])):
        raise ValueError("calibration and test reads differ")
    return [fisher_pvalue(a, na, b, nb, alternative) if na and nb else None
            for a, na, b, nb in zip(calibration["count"], calibration["trials"], test["count"], test["trials"])]


def sample_flag(method, calibration, test, family_size, alpha=ALPHA):
    """Flag of one sample from its executions and the calibration executions, at level ``alpha``."""
    family_size = _integer(family_size, "family_size", 1)
    if len(calibration) != len(test):
        raise ValueError("calibration and test executions differ")
    pvalues = [p for cal, obs in zip(calibration, test) for p in read_pvalues(method, cal, obs)]
    if len(pvalues) != family_size:
        raise ValueError("a sample must contain exactly family_size reads")
    cutoff = alpha / family_size
    return any_flag(None if p is None else p < cutoff for p in pvalues)
