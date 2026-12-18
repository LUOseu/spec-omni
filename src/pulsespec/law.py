"""Small categorical distribution checks on independent complete paths."""

import math
from random import Random


def probabilities(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 128:
        raise ValueError("provide 1..128 probabilities")
    if any(type(x) not in (int, float) or not 0 <= x <= 1 for x in values):
        raise ValueError("probabilities must be finite and in [0,1]")
    norm = math.fsum(values)
    if abs(norm - 1) > 1e-10:
        raise ValueError("probabilities must sum to 1")
    return [x / norm for x in values]


def _survival(stat, df):
    # Gamma survival at half-integer shape via Q(a+1,z) recurrence.
    if stat == 0:
        return 1.0
    z = stat / 2
    if z > 1500:
        return 0.0
    a = 0.5 if df % 2 else 1.0
    tail = math.erfc(math.sqrt(z)) if df % 2 else math.exp(-z)
    while a < df / 2:
        tail += math.exp(a * math.log(z) - z - math.lgamma(a + 1))
        a += 1
    return min(tail, 1.0)


def goodness(target, counts, alpha=0.001):
    """Pearson's test with fixed probabilities. Refuse sparse asymptotics."""
    p = probabilities(target)
    if (
        not isinstance(counts, list)
        or len(counts) != len(p)
        or any(type(n) is not int or n < 0 for n in counts)
        or not sum(counts)
    ):
        raise ValueError("one nonnegative integer count per bin, positive total required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    n = sum(counts)
    expected = [n * x for x in p]
    tv = math.fsum(abs(m / n - x) for x, m in zip(p, counts, strict=True)) / 2
    result = dict(samples=n, tv=tv, alpha=alpha)
    if any(x == 0 and m for x, m in zip(p, counts, strict=True)):
        return dict(**result, verdict="OFF_SUPPORT")
    active = [(e, m) for e, m in zip(expected, counts, strict=True) if e]
    if len(active) == 1:
        return dict(**result, verdict="ON_SINGLETON_SUPPORT")
    if any(e < 5 for e, _ in active):
        return dict(**result, verdict="INSUFFICIENT_COUNTS")
    stat = math.fsum((m - e) ** 2 / e for e, m in active)
    df = len(active) - 1
    pvalue = _survival(stat, df)
    return dict(
        **result,
        statistic=stat,
        df=df,
        p_value=pvalue,
        verdict="REJECT" if pvalue < alpha else "NOT_REJECTED",
    )


def _draw(rng, weights):
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def propose(rng, p, q, *, biased=False):
    """One speculative token with a deliberately incorrect negative control."""
    i = _draw(rng, q)
    if rng.random() * q[i] < p[i]:
        return i
    residual = [max(0.0, x - y) for x, y in zip(p, q, strict=True)]
    return _draw(rng, p if biased else residual)


def demo(seed=17, n=20000):
    """Measure 00,01,10,11. Both samplers have identical one-token marginals."""
    result = {}
    for biased, label in [(False, "correct"), (True, "resample_target_on_reject")]:
        rng = Random(seed)
        counts = [0] * 4
        for _ in range(n):
            first = rng.randrange(2)
            p = [0.8, 0.2] if first == 0 else [0.2, 0.8]
            second = propose(rng, p, p[::-1], biased=biased)
            counts[2 * first + second] += 1
        target = [0.4, 0.1, 0.1, 0.4]
        result[label] = dict(counts=counts, target=target, **goodness(target, counts))
    return result
