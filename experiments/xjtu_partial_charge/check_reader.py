"""Verify the fast MAT reader against SciPy on one complete battery in each XJTU batch."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from .read_mat import read_cell


def verify_battery(content):
    rows, summary = read_cell(content)
    reference = loadmat(BytesIO(content), variable_names=["data", "summary"], simplify_cells=True)
    np.testing.assert_array_equal(summary["discharge_capacity_Ah"], reference["summary"]["discharge_capacity_Ah"])
    sample_count = 0
    for row, expected in zip(rows, reference["data"], strict=True):
        for field in ("relative_time_min", "current_A", "voltage_V", "capacity_Ah"):
            np.testing.assert_array_equal(row[field], np.ravel(expected[field]))
        if row["description"] != expected["description"]:
            raise ValueError("Cycle descriptions differ")
        sample_count += len(row["current_A"])
    return len(reference["data"]), sample_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/mat_reader_check.csv")
    args = parser.parse_args()
    checked = []
    with ZipFile(args.archive) as source:
        for batch in range(1, 7):
            name, = [name for name in source.namelist()
                     if f"/Batch-{batch}/" in name and name.endswith("_battery-1.mat")]
            cycles, samples = verify_battery(source.read(name))
            checked.append((batch, Path(name).stem, cycles, samples))
            print(f"{Path(name).stem}: {cycles} cycles, {samples} samples match SciPy", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["batch", "battery", "verified_cycles", "verified_samples_per_signal"])
        writer.writerows(checked)


if __name__ == "__main__":
    main()
