"""Leave one development cell or one OOF fold out of Peng's blend selection."""
import json

import numpy as np
import pandas as pd

from benchmarks.peng_cnn_blend import CNN, choose
from soh.blend_selection import mix
from soh.metrics import summarize
from soh.peng.charge_reference import postprocess


def weight_sensitivity(frame, incumbent, current_recipe, folds):
    """Repeat blend selection and score the omitted cells separately.

    Base predictions, stopping epochs and the reference ensemble stay fixed.
    """
    cell_ids = frame.index.get_level_values("cell").to_numpy()
    incumbent = np.asarray(incumbent)
    heldout_folds = [tuple(f["valid"]) for f in folds]
    development = [c for fold in heldout_folds for c in fold]
    if len(set(development)) != len(development) or set(cell_ids) != set(development):
        raise ValueError("Validation folds must partition the development batteries")
    omissions = [("cell", i, (c,)) for i, fold in enumerate(heldout_folds) for c in fold]
    omissions += [("fold", i, fold) for i, fold in enumerate(heldout_folds)]
    rows = []
    for mode, fold, omitted in omissions:
        held = np.isin(cell_ids, omitted)
        plans, _ = choose(frame.loc[~held], incumbent[~held], current_recipe)
        plan = plans["selected"]
        weights = plan["weights"]
        validation = frame.loc[held]
        old = incumbent[held]
        prediction = old if plan["kind"] == "incumbent" else postprocess(
            mix(validation, weights), validation, plan["postprocessing"])
        y = validation.target.to_numpy()
        _, before = summarize(cell_ids[held], y, old)
        _, after = summarize(cell_ids[held], y, prediction)
        cells = before.merge(after, on=["cell", "rows"], suffixes=("_current", "_refit"), validate="one_to_one")
        rows.append(cells.assign(resampling=mode, omitted_fold=fold,
                                 omitted_cells=",".join(omitted), selected_kind=plan["kind"],
                                 cnn_weight=weights.get(CNN[0], 0.), cbam_weight=weights.get(CNN[1], 0.),
                                 total_cnn_weight=sum(weights.get(name, 0.) for name in CNN),
                                 recipe=json.dumps(plan, sort_keys=True, separators=(",", ":"))))
    return pd.concat(rows, ignore_index=True)
