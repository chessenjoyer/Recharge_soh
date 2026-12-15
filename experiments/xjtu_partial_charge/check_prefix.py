"""Check suffix invariance, the unobserved between-sample endpoint, and interrupted charges."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from extract import ROOT, LIMITS, profile
from read_mat import read_cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"results/prefix_invariance.csv")
    args = parser.parse_args()
    checks=[]
    with ZipFile(args.archive) as source:
        names = sorted(n for n in source.namelist() if n.endswith("_battery-1.mat"))
        if len(names) != 6 or len({Path(n).stem for n in names}) != 6:
            raise ValueError("Expected six distinct reference battery files")
        for name in names:
            records,_ = read_cell(source.read(name))
            for j,record in enumerate(records):
                if j not in (1,5,12):
                    continue
                actual,diag = profile(record)
                t = np.asarray(record["relative_time_min"],float)*60
                for k,window in enumerate(LIMITS):
                    if window+"_observed_s" not in diag:
                        continue
                    a = np.flatnonzero(record["current_A"] > .04)[0]
                    threshold = np.flatnonzero(t[a:] - t[a] >= diag[window+"_observed_s"])[0] + a
                    truncated = {key:val[:threshold+1] if isinstance(val,np.ndarray) else val for key,val in record.items()}
                    clipped,_ = profile(truncated)
                    np.testing.assert_array_equal(actual[k],clipped[k])
                    gap = diag[window+"_observed_s"] - actual[k,-2]
                    changed = dict(truncated)
                    changed["voltage_V"] = truncated["voltage_V"].copy()
                    changed["current_A"] = truncated["current_A"].copy()
                    if gap > 1e-8:
                        changed["voltage_V"][-1] += .8
                        changed["current_A"][-1] += 1
                        altered,_=profile(changed)
                        np.testing.assert_array_equal(actual[k],altered[k])
                    checks.append(dict(cell=Path(name).stem,mat_index=j,window=window,confirmation_lag_s=gap,
                                       suffix_invariant=True,overshooting_sample_mutated=gap>1e-8))
                if j==12:
                    break
    def synth(t,i):
        return dict(relative_time_min=np.array(t)/60,voltage_V=np.linspace(3.7,4.0,len(t)),
                    current_A=np.array(i),description="synthetic")
    cross=profile(synth([0,60,120,180,240,300],[3.6,0,3.6,3.6,3.6,-1]))[0]
    assert np.isclose(cross[0,-2],160) and not np.isfinite(cross[1]).any()
    assert not np.isfinite(profile(synth([0,60,120],[-1,4,4]))[0]).any()
    assert not np.isfinite(profile(synth([0,30,0,60],[3.6,3.6,3.6,3.6]))[0][:3]).any()
    expected = {(Path(n).stem, j, w) for n in names for j in (1,5,12) for w in LIMITS}
    actual = {(r["cell"], r["mat_index"], r["window"]) for r in checks}
    if actual != expected or len(checks) != len(expected):
        raise ValueError("Incomplete battery, cycle or charge-window coverage in the prefix audit")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(checks).to_csv(args.output,index=False)
    print(f"{len(checks)} real prefixes verified; pause, reversal and reset cases passed")


if __name__=="__main__":
    main()
