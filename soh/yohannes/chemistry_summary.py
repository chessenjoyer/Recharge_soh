"""Consolidate independent runs and compare only explicitly aligned observations."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soh.constants import ARTIFACTS, PROCESSED_RESULTS
from soh.release.plot_style import paper_style
from soh.yohannes.chemistry_data import FOLDERS
from soh.yohannes.chemistry_models import scores


def consolidate(source, out):
    tables = source / "tables"
    models, configs, archive = [], [], []
    summary, splits = [], {}
    for group in FOLDERS:
        def read(name):
            return pd.read_csv(tables / f"{group}_{name}.csv")
        models.extend([read("models"), read("after_charge_models")])
        configs.extend([read("validation"), read("after_charge_validation")])
        reference = read("reference")
        archive.append(reference)
        published = reference.loc[reference.run == "mean_10_metrics"].iloc[0]
        splits[group] = {}
        for name in ("split", "after_charge_split"):
            splits[group].update(json.loads((tables / f"{group}_{name}.json").read_text(encoding="utf8")))
        group_models = pd.concat(models[-2:], ignore_index=True)
        aligned = None
        for mode in ("online", "after_charge", "offline", "checkpoint"):
            p = pd.read_csv(source / "predictions" / f"{group}_{mode}_predictions.csv.gz")
            p = p.rename(columns={"target": f"target_{mode}", "prediction": mode})
            aligned = p if aligned is None else aligned.merge(p, on=["cell", "cycle"], validate="one_to_one")
        truth = aligned.target_offline.to_numpy()
        for mode in ("online", "after_charge", "checkpoint"):
            np.testing.assert_allclose(aligned[f"target_{mode}"], truth, atol=8e-8, rtol=0)
        reference_common = scores(truth, aligned.checkpoint)
        for mode in ("online", "after_charge", "offline"):
            part = group_models[group_models["mode"] == mode]
            single = part[part.best_single_on_valid].iloc[0]
            blend = part[part.family == "blend"].iloc[0]
            row = dict(dataset=group, mode=mode, train_cells=len(splits[group][mode]["train"]["cells"]),
                       val_cells=len(splits[group][mode]["valid"]["cells"]),
                       test_cells=len(splits[group][mode]["test"]["cells"]), rows=int(blend.rows),
                       rmse_pp=blend.rmse_pp, mape_pct=blend.mape_pct,
                       best_single=single.family, single_rmse_pp=single.rmse_pp,
                       single_mape_pct=single.mape_pct,
                       rmse_gain_vs_single_pct=100*(1-blend.rmse_pp/single.rmse_pp),
                       mape_gain_vs_single_pct=100*(1-blend.mape_pct/single.mape_pct),
                       common_rows=len(aligned), archive_rows=published.rows,
                       archive_labels_match_offline=published.exact_rows,
                       archive_mean10_rmse_pp=published.rmse_pp, archive_mean10_mape_pct=published.mape_pct,
                       composition=blend.config)
            metrics = scores(truth, aligned[mode])
            for name in ("rmse_pp", "mape_pct"):
                row[f"common_{name}"] = metrics[name]
                row[f"checkpoint_common_{name}"] = reference_common[name]
            summary.append(row)
    joined = pd.DataFrame(summary)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "refit_blend.csv").is_file():
        hybrid = pd.read_csv(out / "refit_blend.csv")
        cols = {"rmse_pp": "hybrid_rmse_pp", "mape_pct": "hybrid_mape_pct", "weights": "hybrid_weights"}
        joined = joined.merge(hybrid[["dataset", "mode", *cols]].rename(columns=cols),
                              on=["dataset", "mode"], how="left", validate="one_to_one")
    joined.to_csv(out / "summary.csv", index=False)
    for name, rows in (("models", models), ("validation", configs), ("archive", archive)):
        pd.concat(rows, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
    plot(joined, out / "comparison.png")


def plot(summary, path):
    groups = list(FOLDERS)
    def series(mode):
        return summary.loc[summary["mode"] == mode].set_index("dataset").loc[groups]
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), layout="constrained")
        for ax, measure, label in zip(axes, ("rmse_pp", "mape_pct"), ("RMSE, п.п. SoH", "MAPE, %")):
            pos = np.arange(len(groups))
            for offset, mode, title, color, mark in (
                (-.24, "online", "До текущей зарядки", "#0072b2", "o"),
                (-.08, "after_charge", "После зарядки", "#009e73", "s"),
                (.08, "offline", "После фильтра 3σ", "#cc79a7", "^"),
                (.24, "checkpoint", "PI-EKAN, среднее 10 сетей", "#222222", "x"),
            ):
                frame = series("offline" if mode == "checkpoint" else mode)
                key = ("checkpoint_common_" if mode == "checkpoint" else "common_") + measure
                ax.scatter(frame[key], pos + offset, c=color, marker=mark, s=29, label=title, zorder=3)
            ax.set_yticks(pos, ["HNEI (PS-BO)" if g == "NCM_LCO" else g for g in groups])
            ax.invert_yaxis()
            ax.set_xlabel(label + " · логарифмическая шкала")
            ax.set_xscale("log")
            ticks = [.1, .2, .5, 1, 2, 5, 10]
            ax.set_xticks(ticks, ["0,1", "0,2", "0,5", "1", "2", "5", "10"])
            ax.set_xlim(.075, 11)
            ax.grid(axis="x", alpha=.2)
        axes[1].tick_params(labelleft=False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
        fig.text(.5, -.085, "Для HNEI крест показывает ошибку авторских сетей на признаках окна 59–98%.\n"
                 "Опубликованные прогнозы этих сетей воспроизводятся на окне 30–70%.",
                 ha="center", va="top", fontsize=9)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARTIFACTS / "yohannes_chemistry_refit")
    parser.add_argument("--out", type=Path, default=PROCESSED_RESULTS / "yohannes_chemistries")
    args = parser.parse_args()
    consolidate(args.source, args.out)
