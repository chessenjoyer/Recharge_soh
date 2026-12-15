"""Extract causal charge windows and independent Wang row fingerprints from the XJTU archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from read_mat import read_cell

ROOT = Path(__file__).resolve().parent
LIMITS = {"q10": .10, "q25": .25, "q50": .50}
WINDOWS = (*LIMITS, "full")
POINTS = 12


def first_charge(record):
    t = np.asarray(record["relative_time_min"], float) * 60
    v = np.asarray(record["voltage_V"], float)
    i = np.asarray(record["current_A"], float)
    if not len(t) == len(v) == len(i) or not len(t):
        return None, "invalid_length"
    invalid = ~np.isfinite(t) | ~np.isfinite(v) | ~np.isfinite(i)
    active = np.flatnonzero((i > .04) | (i < -.04) | invalid)
    if not len(active):
        return None, "no_charge"
    start = active[0]
    if invalid[start] or i[start] < -.04:
        return None, "invalid_before_start" if invalid[start] else "discharge_before_start"
    t, v, i, invalid = t[start:], v[start:], i[start:], invalid[start:]
    reset = np.r_[False, np.diff(t) < 0]
    stop = np.flatnonzero(invalid | reset | (i < -.04))
    end = int(stop[0]) if len(stop) else len(t)
    reason = "record_end"
    if len(stop):
        reason = "invalid_signal" if invalid[end] else "discharge" if i[end] < -.04 else "stage_reset"
    if end < 2:
        return None, reason
    return (t[:end] - t[0], v[:end], i[:end]), reason


def curve(t, v, i, q, stop):
    grid = np.linspace(0, stop, POINTS)
    right = np.searchsorted(q, grid, side="left")
    pos = np.where(q[right] == grid, right, right - 1)
    elapsed = t[pos] + np.divide(3600 * (grid - q[pos]), i[pos],
                                  out=np.zeros_like(grid), where=i[pos] > .04)
    return np.r_[v[pos], i[pos], elapsed, stop]


def profile(record):
    signals, reason = first_charge(record)
    missing = np.full((len(WINDOWS), POINTS*3 + 1), np.nan)
    diagnostic = {"end": reason, "description": str(record["description"])}
    # Row linkage uses the full charge sensor window, even for an ineligible raw prefix.
    # No fingerprint or CSV descriptor is present in any predictor array.
    if signals is None:
        t = np.asarray(record["relative_time_min"], float) * 60
        reset = np.flatnonzero(np.diff(t) < 0)
        end = reset[0]+1 if len(reset) else len(t)
        t, v, i = t[:end], record["voltage_V"][:end], record["current_A"][:end]
    else:
        t, v, i = signals
        dt = np.diff(t)
        amperes = np.where(i > .04, i, 0.)
        q = np.r_[0., np.cumsum(dt * amperes[:-1] / 3600)]
        diagnostic.update(charge_ah=q[-1], stage_s=t[-1], pause_s=np.sum(dt[amperes[:-1]==0]),
                          max_gap_s=dt.max(), equal_t=int((dt == 0).sum()))
        for index, key in enumerate(WINDOWS):
            if key == "full":
                if reason not in ("stage_reset", "discharge") or q[-1] <= 0:
                    continue
                limit = q[-1]
            else:
                limit = LIMITS[key]
                if q[-1] < limit:
                    continue
            missing[index] = curve(t, v, i, q, limit)
            crossing = np.searchsorted(q, limit, side="left")
            diagnostic[key+"_observed_s"] = t[-1] if key=="full" else t[crossing]

    for name, mask, signal in [("cvi", (i >= .1) & (i <= .5), i),
                               ("cc", (v >= 4) & (v <= 4.195) & (i > .04), v)]:
        where = np.flatnonzero(mask)
        if len(where) >= 2:
            diagnostic[name+"_s"] = t[where[-1]] - t[where[0]]
            diagnostic[name+"_mean"] = np.mean(signal[where])
            diagnostic[name+"_std"] = np.std(signal[where])
    return missing, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes() + (ROOT / "read_mat.py").read_bytes()).hexdigest()
    with ZipFile(args.archive) as source:
        for name in sorted(n for n in source.namelist() if "_battery-" in n and n.endswith(".mat")):
            cell = Path(name).stem
            output = cache / f"{cell}.npz"
            tag = cache / f"{cell}.json"
            identity = {"code_sha256": digest, "member": name, "crc32": source.getinfo(name).CRC}
            if output.exists() and tag.exists() and json.loads(tag.read_text()) == identity:
                continue
            records, summary = read_cell(source.read(name))
            rows, windows = [], []
            for mat_index, record in enumerate(records):
                curves, row = profile(record)
                row.update(cell=cell, mat_index=mat_index, raw_discharge_ah=summary["discharge_capacity_Ah"][mat_index])
                rows.append(row)
                windows.append(curves)
            pd.DataFrame(rows).to_csv(cache / (cell+".csv.gz"), index=False)
            temp = cache / f"{cell}.tmp.npz"
            np.savez_compressed(temp, windows=np.asarray(windows,np.float32))
            temp.replace(output)
            tag.write_text(json.dumps(identity))
            print(cell, len(rows), flush=True)


if __name__ == "__main__":
    main()
