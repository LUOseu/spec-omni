"""Audio compression for a single unpadded clip. Torch is an optional dependency."""

import json
import math
from pathlib import Path

RATIOS = (0.25, 0.5, 0.75, 1.0)
# The archived CPU record and learned policies cover exactly these methods.
METHODS = ("uniform", "merge", "triage")
SERVING_METHODS = (*METHODS, "tetris")
POLICY_FORMAT = "pulsespec.audio-risk.v1"
BANDIT_FORMAT = "pulsespec.audio-bandit.v1"
FEATURES = (
    "log_frames",
    "energy_mean",
    "energy_std",
    "energy_range",
    "low_energy_fraction",
    "delta_mean",
    "delta_std",
    "delta_max",
)


def keep_count(n: int, ratio: float) -> int:
    """Decide the packed length before scheduler admission."""
    if type(n) is not int or n <= 0 or type(ratio) not in (int, float) or ratio not in RATIOS:
        raise ValueError(f"expected a positive token count and a ratio in {RATIOS}")
    return max(1, math.ceil(n * ratio))


def load_prior(path):
    """Load a single FP32 linear prior (weights followed by bias) on CPU."""
    import numpy as np
    import torch

    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        array.close()
        raise ValueError("expected a single .npy array")
    if array.ndim != 1 or array.size < 2 or array.dtype.kind != "f":
        raise ValueError("expected a floating vector [D+1]")
    prior = torch.from_numpy(array.astype(np.float32))
    if not torch.isfinite(prior).all():
        raise ValueError("nonfinite prior")
    return prior


def transition_indices(states, k):
    """AudioTETRIS Eq. 1 on one intermediate encoder sequence. Return chronological top-k."""
    import torch

    if (
        states.ndim != 2
        or not states.is_floating_point()
        or not states.shape[1]
        or type(k) is not int
        or not 1 <= k <= len(states)
    ):
        raise ValueError("expected floating [time,channels] encoder states and valid k")
    x = states.float()
    scores = torch.cat((x.new_zeros(1), (x[1:] - x[:-1]).square().sum(dim=-1)))
    # Unit-mean normalization doesn't affect ranks. Constant clips keep earliest ties.
    return scores.argsort(descending=True, stable=True)[:k].sort().values


def compress(features, k: int, method: str, prior=None):
    """Return [k,D] embeddings and chronological indices into [N,D].

    For merging, indices are the lower midpoints of the original spans.
    All operations over frames stay on the input device. Ties prefer earlier
    positions. The full path aliases the input and needs no prior.
    """
    import torch

    if features.ndim != 2 or not features.is_floating_point() or min(features.shape) == 0:
        raise ValueError("expected nonempty floating features [N,D]")
    n, d = features.shape
    if type(k) is not int or not 1 <= k <= n or method not in METHODS:
        raise ValueError(f"expected 1 <= k <= {n} and a method in {METHODS}")
    device = features.device
    if k == n:
        return features, torch.arange(n, device=device)
    if method == "merge":
        # Keep the k-1 largest acoustic transitions, mean-pool each resulting
        # contiguous group. Offsets are increasing and span [0, n] by construction.
        x = features.float()
        similarity = torch.nn.functional.cosine_similarity(x[1:], x[:-1], dim=1)
        cuts = similarity.argsort(stable=True)[: k - 1].sort().values + 1
        offsets = torch.cat((cuts.new_zeros(1), cuts, cuts.new_full((1,), n)))
        pooled = torch.segment_reduce(x, "mean", offsets=offsets, unsafe=True)
        return pooled.to(features.dtype), (offsets[:-1] + offsets[1:] - 1) // 2
    if method == "triage":
        if not isinstance(prior, torch.Tensor) or prior.shape != (d + 1,):
            raise ValueError(f"expected a Triage prior with {d} weights and one bias")
        prior = prior.to(device=device, dtype=torch.float32)
        scores = features.float() @ prior[:-1] + prior[-1]
        indices = scores.argsort(descending=True, stable=True)[:k].sort().values
    else:
        # Midpoint of each equal-duration bin. No endpoint rounding or duplicates.
        indices = ((2 * torch.arange(k, device=device) + 1) * n) // (2 * k)
    return features.index_select(0, indices), indices


def budget_features(mel) -> list[float]:
    """Summarize unpadded [mel bins, frames] log-Mel values before encoding."""
    import torch

    if mel.ndim != 2 or not mel.is_floating_point() or min(mel.shape) == 0:
        raise ValueError("expected nonempty floating log-Mel features [M,T]")
    x = mel.detach().float()
    energy = x.mean(dim=0)
    lo, hi = energy.aminmax()
    delta = (x[:, 1:] - x[:, :-1]).abs().mean(dim=0) if x.size(1) > 1 else x.new_zeros(1)
    summary = torch.stack(
        [
            energy.mean(),
            energy.std(unbiased=False),
            hi - lo,
            (energy <= lo + 0.1 * (hi - lo)).float().mean(),
            delta.mean(),
            delta.std(unbiased=False),
            delta.amax(),
        ]
    )
    return validate_features([math.log(x.size(1)), *summary.tolist()])


def validate_features(values):
    if (
        not isinstance(values, list)
        or len(values) != len(FEATURES)
        or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
    ):
        raise ValueError(f"expected {len(FEATURES)} finite audio features")
    return values


def choose_ratio(risks, threshold):
    """Smallest budget below the calibrated risk threshold, otherwise full."""
    for ratio, risk in zip((0.5, 0.75), risks, strict=True):
        if risk <= threshold:
            return ratio
    return 1.0


class _Ensemble:
    """CPU networks shared by the risk estimator and the three-action actor."""

    format: str
    ratios: tuple[float, ...]
    limits: tuple[float, float]

    def __init__(self, data):
        import torch

        if (
            data["format"] != self.format
            or data["method"] not in METHODS
            or data["features"] != list(FEATURES)
            or data["ratios"] != list(self.ratios)
        ):
            raise ValueError("incompatible policy metadata")
        self.method = data["method"]
        self.threshold = data["threshold"]
        if (
            type(self.threshold) not in (int, float)
            or not self.limits[0] <= self.threshold <= self.limits[1]
        ):
            raise ValueError("invalid policy threshold")

        def read(name, shape):
            value = torch.tensor(data[name], device="cpu", dtype=torch.float32)
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError(f"invalid policy tensor {name}")
            return value

        width = len(FEATURES)
        self.center = read("center", (width,))
        self.scale = read("scale", (width,))
        if (self.scale <= 0).any():
            raise ValueError("invalid feature scale")
        self.w1 = read("w1", (3, 16, width))
        self.b1 = read("b1", (3, 16))
        self.w2 = read("w2", (3, len(self.ratios), 16))
        self.b2 = read("b2", (3, len(self.ratios)))

    def _logits(self, features: list[float]):
        import torch

        x = torch.tensor(validate_features(features), device="cpu", dtype=torch.float32)
        z = (x - self.center) / self.scale
        hidden = torch.tanh(self.w1 @ z + self.b1)
        logits = torch.bmm(self.w2, hidden.unsqueeze(-1)).squeeze(-1) + self.b2
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite policy prediction")
        return logits


class BudgetPolicy(_Ensemble):
    """Two independent supervised regression risks."""

    format = POLICY_FORMAT
    ratios = (0.5, 0.75)
    limits = (-1.0, 1.0)

    def risks(self, features: list[float]) -> list[float]:
        return self._logits(features).sigmoid().mean(dim=0).tolist()

    def __call__(self, features: list[float]) -> float:
        return choose_ratio(self.risks(features), self.threshold)


class BanditPolicy(_Ensemble):
    """A three-action contextual policy. Greedy serving preserves audio prefix reuse."""

    format = BANDIT_FORMAT
    ratios = (0.5, 0.75, 1.0)
    limits = (0.0, 1.01)

    def probabilities(self, features: list[float]) -> list[float]:
        return self._logits(features).softmax(dim=-1).mean(dim=0).tolist()

    def decide(self, features: list[float]) -> tuple[float, list[float]]:
        probs = self.probabilities(features)
        best = max(probs)
        action = self.ratios[probs.index(best)] if best >= self.threshold else 1.0
        return action, probs

    def __call__(self, features: list[float]) -> float:
        return self.decide(features)[0]


def load_policy(path):
    """Restore a three-seed decision ensemble without pickling or touching RNG."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        policy_type = BanditPolicy if data["format"] == BANDIT_FORMAT else BudgetPolicy
        return policy_type(data)
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("malformed audio policy") from exc
