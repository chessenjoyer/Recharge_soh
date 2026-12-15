"""Compare two completed Peng/Liu runs and audit the epoch selections."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from soh.peng.liu_models import NAMES


def audit_epochs(run, groups, patience, cap):
    """Verify battery isolation and early-stopping records for every fitted model."""
    epochs = []
    for group in groups:
        for stage in [*(f"fold{i}" for i in range(3)), *(f"seed{i}" for i in range(5))]:
            folder = run / group / stage
            split = json.loads((folder / "stopping_split.json").read_bytes())
            context = json.loads((folder / "context.json").read_bytes())
            fit, stop = set(split["fit_cells"]), set(split["stop_cells"])
            training = fit | stop
            if (not fit or not stop or not fit.isdisjoint(stop)
                    or training != set(context["source"]) or not training.isdisjoint(context["query"])):
                raise ValueError(f"Incorrect early-stopping battery split in {folder}")
            if split["fit_rows"] + split["stop_rows"] != context["rows"]:
                raise ValueError(f"Incorrect early-stopping row counts in {folder}")
            for name in NAMES:
                record = json.loads((folder / f"{name}_epochs.json").read_bytes())
                curve = np.asarray(record["curve_rmse_pp"])
                best, last = record["best_epoch"], record["stopped_epoch"]
                if not curve.size or not np.isfinite(curve).all() or best != 1 + curve.argmin():
                    raise ValueError(f"Invalid best epoch for {name} in {folder}")
                if last != len(curve) or last > cap or (last < cap and last - best != patience):
                    raise ValueError(f"Invalid stopping epoch for {name} in {folder}")
                epochs.append((group, stage, name, best, last, curve.min()))
    return pd.DataFrame(epochs, columns=["group","stage","model","best_epoch","stopped_epoch","best_rmse_pp"])


def report(run, short, output):
    protocol = json.loads((run / "protocol.json").read_bytes())
    patience, cap = protocol["patience"], protocol["epochs"]
    if not patience:
        raise ValueError("Expected an early-stopping run")
    long = pd.read_csv(run / "comparison.csv").set_index("group")
    old = pd.read_csv(short / "comparison.csv").set_index("group").loc[long.index]
    unchanged = ["author_rmse", "author_mape", "current_rmse", "current_mape", "rows"]
    np.testing.assert_allclose(long[unchanged], old[unchanged], atol=1e-8, rtol=0)
    metrics = pd.read_csv(run / "by_seed.csv")
    expected_keys = pd.MultiIndex.from_product([long.index, (*NAMES, "current", "extended"), range(5)])
    actual_keys = pd.MultiIndex.from_frame(metrics[["group", "model", "seed"]])
    if len(long) != 11 or actual_keys.has_duplicates or set(actual_keys) != set(expected_keys):
        raise ValueError("Expected five refits per model and group")
    epoch_table = audit_epochs(run, long.index, patience, cap)
    result = long[["author_model", *unchanged, "extended_rmse", "extended_mape", "weights"]].copy()
    result["short_rmse"] = old.extended_rmse
    result["short_mape"] = old.extended_mape
    singles = {}
    for label, path in [("short", short), ("long", run)]:
        scores = pd.read_csv(path / "models.csv")
        if label == "long":
            expected = metrics.groupby(["group","model"])[["macro_rmse_pp","macro_mape_pct"]].median()
            actual = scores.set_index(["group","model"]).loc[expected.index, expected.columns]
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
        singles[label] = scores.groupby("model")[["macro_rmse_pp","macro_mape_pct"]].mean()
        pi = scores.query("model == 'PIKAN_opt'").set_index("group")
        result[[f"pikan_{label}_rmse", f"pikan_{label}_mape"]] = pi.loc[result.index, ["macro_rmse_pp", "macro_mape_pct"]]
    def pair(row, prefix):
        return f"{row[prefix+'_rmse']:.4f} / {row[prefix+'_mape']:.4f}".replace(".", ",")
    lines = ["# Ранняя остановка моделей Liu на 11 группах Peng", "",
             "RMSE в процентных пунктах SoH / MAPE в процентах. У Peng указаны метрики повтора авторской модели. "
             "Каждая группа имеет одинаковый вес. Для каждой метрики группы взята медиана пяти запусков.", "",
             "| Группа | Peng | Текущий ReCharge | Ансамбль, 16 эпох | Ансамбль, до 200 | PIKAN_opt, 16 эпох | PIKAN_opt, до 200 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group, row in [*result.iterrows(), ("Среднее", result.mean(numeric_only=True))]:
        cells = [pair(row, key) for key in ["author", "current", "short", "extended", "pikan_short", "pikan_long"]]
        lines.append("| " + " | ".join([group, *cells]) + " |")
    lines += ["", "## Результаты отдельных моделей", "",
              "Для каждой сети проведено 88 отдельных подборов эпохи. Показаны средние тестовые ошибки по 11 группам.", "",
              "| Модель | 16 эпох, RMSE / MAPE | С ранней остановкой, RMSE / MAPE | Медиана лучшей эпохи | Остановок раньше лимита |",
              "|---|---:|---:|---:|---:|"]
    for name in NAMES:
        trained = epoch_table.loc[epoch_table.model == name]
        vals = [" / ".join(f"{v:.4f}".replace(".", ",") for v in singles[k].loc[name]) for k in ("short", "long")]
        lines.append(f"| {name} | {vals[0]} | {vals[1]} | {trained.best_epoch.median():g} | "
                     f"{(trained.stopped_epoch < cap).sum()} / {len(trained)} |")
    lines += ["", f"Все восемь сетей используют до {cap} эпох, разогрев {protocol['warmup_epochs']} эпох, "
              f"patience {patience}. На внутренних батареях отслеживается средняя по батареям RMSE. "
              "Для каждого фолда и seed выбирается своя лучшая эпоха. Затем сеть с тем же seed и расписанием "
              "обучается заново на полном обучающем контексте до выбранной эпохи. "
              "Внешние валидационные батареи используются для подбора весов ансамбля. "
              "Веса всех групп фиксируются до тестовой оценки.", "",
              "[Составы ансамблей и сравнение](budget_comparison.csv) · [Эпохи для всех моделей](epochs.csv) · "
              "[Все модели и группы](models.csv) · [Метрики каждого seed](by_seed.csv)"]
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "budget_comparison.csv")
    epoch_table.to_csv(output / "epochs.csv", index=False)
    for name in ["comparison.csv","models.csv","by_seed.csv","protocol.json","weights.json"]:
        shutil.copyfile(run / name, output / name)
    (output / "README.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(lines[:17]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "short", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.short, args.output)
