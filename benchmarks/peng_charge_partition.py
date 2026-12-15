"""Fit charge-partition candidates on the released Peng contexts and lock blends before test."""

from soh.peng.candidate_benchmark import run
from soh.peng.charge_partition import NAMES, predictions


if __name__ == "__main__":
    run(__doc__, "peng_charge_partition", predictions, NAMES)
