"""Check that edits to later cycles leave earlier features unchanged, with and without regime labels."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.xjtu_pooled.protocol import GROUPS, Protocol, flatten


def check(artifacts):
    protocol = Protocol(artifacts)
    dev, test = protocol.split(None)
    train = flatten(dev)
    groups_checked = 0
    for g in GROUPS:
        held = test[g]
        damaged = []
        for c in held:
            x = c.X.copy()
            x[len(x) // 2:] += np.arange(1, x.shape[1] + 1) * 1000.
            damaged.append(replace(c, X=x))
        for tagged in (False, True):
            x0, y0, ids, q0 = protocol.design(train, held, tagged)
            x1, y1, idx, q1 = protocol.design(train, damaged, tagged)
            np.testing.assert_array_equal(x0, x1)
            np.testing.assert_array_equal(y0, y1)
            np.testing.assert_array_equal(ids, idx)
            np.testing.assert_array_equal(q0[:, -6:].sum(axis=1), float(tagged))
            if tagged and not np.all(q0[:, -6 + GROUPS.index(g)] == 1):
                raise ValueError(f"Incorrect regime coding for {g}")
            start = 0
            for c in held:
                cut = start + len(c.rows) // 2
                np.testing.assert_array_equal(q0[start:cut], q1[start:cut])
                if np.array_equal(q0[cut, :16], q1[cut, :16]):
                    raise ValueError("Synthetic future edit failed")
                start += len(c.rows)
        groups_checked += len(held)
    print(f"Verified both input views and prefix invariance on {groups_checked} original test batteries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    check(parser.parse_args().artifacts)
