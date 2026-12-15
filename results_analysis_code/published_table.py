"""Compare scores at the precision reported in each paper."""
import numpy as np
import pandas as pd


METRICS = {"rmse": "paper_rmse_pp", "mape": "paper_mape_pct"}


def attach(tables, file):
    source = pd.read_csv(file)
    if source.duplicated(["protocol", "group"]).any():
        raise ValueError("Duplicate published comparison")
    for protocol, frame in tables.items():
        rows = source[source.protocol.eq(protocol)].drop(columns="protocol")
        overall = rows[rows.group.eq("__overall__")]
        groups = rows[~rows.group.eq("__overall__")]
        if set(groups.group) - set(frame.group):
            raise ValueError(f"{protocol}: unexpected group in article source")
        out = frame.merge(groups, on="group", how="left", validate="one_to_one")
        if len(overall):
            out.attrs["paper_overall"] = overall.iloc[0].to_dict()
        tables[protocol] = out


def wang_test_scores(groups, file):
    """Keep local ID-based scores and use the authors' scorer for journal comparisons."""
    data = groups.set_index("group", verify_integrity=True).copy()
    scored = pd.read_csv(file).set_index("group", verify_integrity=True)
    if set(scored.index) != set(data.index):
        raise ValueError("Missing or unexpected Wang test groups")
    scored = scored.loc[data.index]
    if not data.single_model.equals(scored.single_model):
        raise ValueError("Wang's scorer used a different validation-selected single model")
    for metric in METRICS:
        np.testing.assert_array_equal(scored.matched, data.apply(lambda row: eligible(row, metric), axis=1))
        np.testing.assert_allclose(scored["paper_" + metric], data[METRICS[metric]], atol=1e-8, rtol=0)
        data[f"local_our_{metric}"] = data[f"our_{metric}"]
        for key in (f"our_{metric}", f"single_{metric}"):
            np.testing.assert_allclose(scored["id_" + key], data[key], atol=1e-8, rtol=0)
            if not np.isfinite(scored[key]).all():
                raise ValueError(f"Wang's scorer did not produce all {key} values")
            data[key] = scored[key]
    return data.reset_index()


def eligible(row, metric):
    flag = row.get("comparable_" + metric)
    return pd.notna(flag) and flag in (True, "True", "true", 1) and pd.notna(row.get(METRICS[metric]))


def precision(row, metric):
    value = row.get("paper_" + metric + "_digits")
    return int(value) if pd.notna(value) else 4


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def tests(row, methods):
    result = [[] for _ in range(1 + len(methods))]
    for metric, column in METRICS.items():
        published = row.get(column, np.nan)
        digits = precision(row, metric)
        displays = [decimal(published, digits) if pd.notna(published) else "—"]
        scores = [row[f"{name}_{metric}"] for name in methods]
        displays.extend(decimal(v, 4) if pd.notna(v) else "—" for v in scores)
        # If the paper used another split, rank only the local models at four decimals.
        comparable = eligible(row, metric)
        places = digits if comparable else 4
        ranked = {i + 1: round(float(v), places) for i, v in enumerate(scores) if pd.notna(v)}
        if comparable:
            ranked[0] = round(float(published), places)
        if len(set(ranked.values())) > 1:
            best = min(ranked.values())
            for i, value in ranked.items():
                if value == best:
                    displays[i] = f"**{displays[i]}**"
        for i, text in enumerate(displays):
            result[i].append(text)
    pairs = [" / ".join(values) if any(v != "—" for v in values) else "—" for values in result]
    if all(pd.isna(row.get(column)) for column in METRICS.values()):
        pairs[0] = "—"
    elif not any(eligible(row, metric) for metric in METRICS):
        pairs[0] += " (справочно)"
    return pairs


def summary(groups, total):
    """Show an article aggregate, or the mean of fully matched published groups."""
    total = total.astype(object)
    total["paper_val_rmse_pp"] = total["paper_val_mape_pct"] = np.nan
    for metric, key in METRICS.items():
        total[key] = np.nan
        total[f"comparable_{metric}"] = False
        if groups.apply(lambda row: eligible(row, metric), axis=1).all():
            total[key] = groups[key].mean()
            total[f"comparable_{metric}"] = True
            total[f"paper_{metric}_digits"] = 4
    for name, value in groups.attrs.get("paper_overall", {}).items():
        if name.startswith(("paper_", "comparable_")):
            total[name] = value
    return total


def compare_to_paper(row, method, metric):
    """Return None for rows excluded from the comparison."""
    local = f"{method}_{metric}"
    if not eligible(row, metric) or pd.isna(row[local]):
        return None
    digits = precision(row, metric)
    return round(float(row[local]), digits) < round(float(row[METRICS[metric]]), digits)


def wins(groups, method):
    masks, better = {}, {}
    for metric in METRICS:
        outcomes = groups.apply(compare_to_paper, args=(method, metric), axis=1)
        masks[metric] = outcomes.notna()
        better[metric] = outcomes.eq(True)
    if masks["rmse"].equals(masks["mape"]) and masks["rmse"].any():
        return f"{int((better['rmse'] & better['mape']).sum())}/{int(masks['rmse'].sum())} · обе"
    details = [f"{int(better[k].sum())}/{int(masks[k].sum())} · {k.upper()}" for k in METRICS if masks[k].any()]
    return "<br>".join(details) or "—"


def sources(data):
    notes = []
    linked = set()
    references = data[["table", "source", "scope"]]
    if "paper_overall" in data.attrs:
        overall = data.attrs["paper_overall"]
        references = pd.concat([references, pd.DataFrame([{k: overall.get(k) for k in references}])])
    for row in references.drop_duplicates().itertuples(index=False):
        title, url, scope = row
        note = str(scope) if pd.notna(scope) else ""
        if pd.notna(url) and url not in linked:
            linked.add(url)
            note += f" [{title if pd.notna(title) else 'Источник'}]({url})"
        if note.strip():
            notes.append(note.strip())
    return " ".join(notes) or "Для этого разбиения опубликованный результат не подтверждён."
