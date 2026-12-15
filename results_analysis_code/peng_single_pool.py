"""Paired individual models for Peng. Rank on OOF cycles before opening test forecasts."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from benchmarks.peng_cnn_blend import CNN
from benchmarks.peng_tuned import fit_predict
from soh.constants import PROCESSED_RESULTS, TABPFN_V3_CHECKPOINT
from soh.cycle_data import sha256
from soh.peng.data import read_cells, source_folds, targets
from soh.peng.history import KEY, align
from soh.peng.liu_models import NAMES as LIU_MODELS
from soh.peng.run_data import row_index
from soh.peng.tuned_models import candidate_grid
from soh.sequence_models import FAMILIES
from soh.soh_models import pinned_kan


def keyed_curves(path, models, cells, nominal):
    with np.load(path, allow_pickle=False) as archive:
        rows = pd.DataFrame({name: archive[name] for name in [*KEY, "target", *models]})
    return align(rows, row_index(cells), targets(cells, nominal))[list(models)]


def liu_curves(path, names, source, query, context, seed):
    saved = json.loads((path / "context.json").read_bytes())
    if (saved["seed"] != seed or saved["sample_sha256"] != context["sample_sha256"]
            or saved["source"] != [c.cell_id for c in source] or saved["query"] != [c.cell_id for c in query]
            or saved["query_rows"] != len(row_index(query))):
        raise ValueError(f"{path}: different training context or held-out rows")
    stopping = json.loads((path / "stopping_split.json").read_bytes())
    fit, stop = set(stopping["fit_cells"]), set(stopping["stop_cells"])
    if fit & stop or fit | stop != set(saved["source"]) or (fit | stop) & set(saved["query"]):
        raise ValueError(f"{path}: held-out cells entered training or early stopping")
    return pd.DataFrame({"liu_" + name: np.load(path / f"{name}.npy", allow_pickle=False) for name in names},
                        index=row_index(query))


def article_curves(artifacts, group, file, cells):
    models = list(CNN)
    if group.name.startswith("XJTU"):
        models.extend(["gru", "gru_direction"])
    curves = keyed_curves(artifacts / "peng_charge_articles_det/curves" / group.name / file,
                          models, cells, group.nominal)
    return curves.rename(columns={"gru": "charge_gru", "gru_direction": "charge_gru_direction"})


def validation_pool(artifacts, group, incumbent_frame):
    base = align(pd.read_csv(group.reference / "oof_predictions.csv.gz"),
                 row_index(group.train), targets(group.train, group.nominal))
    names = [trial.name for trial in candidate_grid()]
    pool = base[["target", *names]].copy()
    widths = group.original["widths"]
    neural = group.neural if group.name != "XJTU-2C" else PROCESSED_RESULTS / "peng_capacity_plateau"
    for model in FAMILIES:
        pool[model] = np.load(neural / f"{model}_{widths[model]}_oof.npy", allow_pickle=False)
    if "additive_charge_gp" in incumbent_frame:
        pool["additive_charge_gp"] = incumbent_frame.additive_charge_gp
    blocks = []
    liu = artifacts / "liu_peng_online_200epochs_es20" / group.name
    for i, ((source, query), context) in enumerate(zip(source_folds(group.train), group.folds, strict=True)):
        if [c.cell_id for c in query] != context["valid"] or [c.cell_id for c in source] != context["source"]:
            raise ValueError(f"{group.name}: different validation fold")
        block = article_curves(artifacts, group, f"fold_{i}.npz", query)
        block = block.join(liu_curves(liu / f"fold{i}", LIU_MODELS, source, query, context, 0), validate="one_to_one")
        blocks.append(block)
    folded = pd.concat(blocks, verify_integrity=True).loc[pool.index]
    pool = pool.join(folded, validate="one_to_one")
    if not pool.columns.is_unique or not np.isfinite(pool.to_numpy()).all() or (pool.target <= 0).any():
        raise ValueError(f"{group.name}: invalid OOF candidate pool")
    return pool


def refit_winner(artifacts, group, heldout, name, seed, context):
    """Some base-grid candidates were scored on OOF but omitted from the original test shortlist."""
    spec = json.loads((group.reference.parent / "protocol.json").read_bytes())
    sources = artifacts / "article_sources"
    trial, = (t for t in candidate_grid() if t.name == name)
    args = SimpleNamespace(threads=spec["threads"], device=spec["device"],
                           checkpoint=sources / "tabpfn_v3" / TABPFN_V3_CHECKPOINT)
    if trial.family == "tabpfn" and sha256(args.checkpoint) != spec["checkpoint_sha256"]:
        raise ValueError("TabPFN checkpoint differs from the original grid")
    values, actual = fit_predict(group.train, heldout, group.nominal, group.api, [trial], seed, args,
                                 pinned_kan(sources / "pikan") if trial.family == "kan" else None)
    if actual != context:
        raise ValueError(f"{group.name}/{seed}: different refit context")
    return values[name]


def test_winner(artifacts, group, name):
    heldout = read_cells(group.test_paths, group.roster, group.api)
    index, truth = row_index(heldout), targets(heldout, group.nominal)
    if set(index.get_level_values("cell")) & {c.cell_id for c in group.train}:
        raise ValueError(f"{group.name}: training and test overlap")
    contexts = json.loads((group.reference / "contexts.json").read_bytes())
    base_path = group.neural if name in FAMILIES else group.reference
    table = pd.read_csv(base_path / "test_predictions.csv.gz")
    if set(table.seed) != set(range(5)) or table.duplicated(["seed", *KEY]).any():
        raise ValueError(f"{group.name}: repeated or missing test rows/seeds")
    for seed in range(5):
        frame = align(table[table.seed.eq(seed)], index, truth)
        if name.startswith("liu_"):
            part = artifacts / "liu_peng_online_200epochs_es20" / group.name / f"seed{seed}"
            prediction = liu_curves(part, [name.removeprefix("liu_")], group.train, heldout, contexts[str(seed)], seed)[name]
        elif name in CNN or name.startswith("charge_"):
            prediction = article_curves(artifacts, group, f"test_{seed}.npz", heldout)[name]
        elif name == "additive_charge_gp":
            from soh.peng.additive_gp import posterior
            prediction = posterior(group.train, heldout, group.api, seed, contexts[str(seed)], group.nominal)
        else:
            prediction = frame[name] if name in frame else refit_winner(
                artifacts, group, heldout, name, seed, contexts[str(seed)])
        result = pd.DataFrame({"target": truth, name: prediction}, index=index)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError(f"{group.name}: incomplete aligned test forecasts for {name}")
        yield seed, result
