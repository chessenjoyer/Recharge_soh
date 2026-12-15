"""Compare observed time to issue a prediction and test RMSE on the matched charge cycles."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soh.release.plot_style import paper_style


def main():
    results = Path(__file__).parent / "results"
    order = ["q10", "q25", "q50", "full"]
    labels = ["0,10 А·ч", "0,25 А·ч", "0,50 А·ч", "Весь заряд"]
    coverage = pd.read_csv(results / "coverage.csv")
    times = coverage.query("scope == 'common' and split == 'test' and regime == 'ALL'").set_index("window").loc[order]
    metrics = pd.read_csv(results / "metrics.csv").query("cohort == 'common' and split == 'test' and regime == 'ALL'")
    if len(set(times.available)) != 1 or times.available.min() == 0:
        raise ValueError("The four windows must cover the same matched test charges")
    med, low, high = times[["time_median_s", "time_p10_s", "time_p90_s"]].to_numpy().T / 60
    with paper_style():
        fig, (clock, error) = plt.subplots(1, 2, sharey=True, figsize=(8.5, 3.5))
        y = np.arange(len(order))
        clock.errorbar(med, y, xerr=[med - low, high - med], fmt="o", color="#306b86", capsize=3)
        clock.set_xscale("log")
        clock.set_xlabel("Минуты до выдачи, лог. шкала")
        clock.set_title("Медиана и 10–90-й процентили")
        for key, label, offset, color in [("catboost", "CatBoost", -.11, "#167769"), ("ridge", "Ridge", .11, "#ae5029")]:
            rows = metrics[metrics.model.str.lower() == key].set_index("window", verify_integrity=True).loc[order]
            error.plot(rows.macro_rmse_pp, y + offset, marker="o", linestyle="none", color=color, label=label)
        error.set_xlim(left=0)
        error.set_xlabel("RMSE, п.п. SoH")
        error.set_title("Среднее по тестовым батареям")
        error.legend(fontsize=9, loc="best")
        for ax in (clock, error):
            ax.set_yticks(y, labels)
            ax.grid(axis="x", alpha=.2)
            ax.margins(y=.16)
        clock.invert_yaxis()
        fig.tight_layout()
        fig.savefig(results / "partial_charge_windows.png", dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    main()
