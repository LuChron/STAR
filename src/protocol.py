"""Dataset splits, measurement patterns and fixed-dictionary baselines."""
import numpy as np
from sklearn.model_selection import train_test_split

LABELS = ("WALKING", "RUNNING", "SITTING", "HANDS")
PAPER_RATES = (0.5, 0.75, 0.9)


def sequence_split(names, seed=123):
    unique = sorted(set(names))
    if len(unique) != len(names):
        raise ValueError("Repeated raw sequence name")
    shuffled = np.random.default_rng(seed).choice(unique, len(unique), replace=False)
    train, rest = train_test_split(shuffled, train_size=0.8, random_state=seed)
    valid, test = train_test_split(rest, train_size=0.01 / 0.20, random_state=seed)
    return dict(train=train.tolist(), valid=valid.tolist(), test=test.tolist())


def packet_trace_masks(windows, width, step, missing, seed, run=1):
    """Place retained observations on a shared time axis before taking overlapping windows."""
    length = width + (windows - 1) * step
    keep = round(length * (1 - missing))
    starts = np.arange(0, length, run)
    trace = np.zeros(length, dtype=bool)
    rng = np.random.default_rng(seed)
    for begin in rng.permutation(starts):
        count = min(run, keep, length - begin)
        trace[begin:begin + count] = True
        keep -= count
        if not keep:
            break
    return np.lib.stride_tricks.sliding_window_view(trace, width)[::step].copy()


def window_masks(windows, width, missing, seed):
    """Author's Bernoulli masks with the minimum of three observations per window."""
    rng = np.random.default_rng(seed)
    observations = rng.random((windows, width)) >= np.asarray(missing).reshape(-1, 1)
    for index in np.flatnonzero(observations.sum(axis=1) < 3):
        observations[index] = False
        observations[index, rng.choice(width, 3, replace=False)] = True
    return observations


def orthogonal_lasso(dictionary, observations, penalty):
    projection = observations @ dictionary
    return np.sign(projection) * np.maximum(np.abs(projection) - penalty / 2, 0.0)
