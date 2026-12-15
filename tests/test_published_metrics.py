import pandas as pd

from benchmarks.update_blend_readme import article_cells, dataset_table, score_table
from results_analysis_code.published_table import summary, wins


def test_missing_published_mape_is_not_replaced_by_local_repeat():
    row = pd.Series(dict(paper_rmse_pp=.830, paper_rmse_digits=3, paper_mape_pct=None,
        comparable_rmse=True, comparable_mape=False, author_val_rmse=.3, author_val_mape=.4,
        our_rmse=.8304, our_mape=.56, single_rmse=.9315, single_mape=.62))
    paper, ensemble, _ = article_cells(row, "our", "single")
    assert paper == ("—", "**0,830** / —")
    assert "**0,8304**" in ensemble[1]
    assert wins(pd.DataFrame([row]), "our") == "0/1 · RMSE"


def test_incompatible_publication_is_context_only():
    row = dict(paper_rmse_pp=4., paper_mape_pct=3., paper_rmse_digits=2, paper_mape_digits=2,
               comparable_rmse=False, comparable_mape=False, our_rmse=1., our_mape=1.)
    data = pd.DataFrame([row])
    assert article_cells(data.iloc[0], "our")[0] == ("—", "4,00 / 3,00 (справочно)")
    assert wins(data, "our") == "—"
    assert pd.isna(summary(data, pd.Series(dtype=float)).paper_rmse_pp)


def test_published_validation_has_its_own_column_when_present():
    local = ("1 / 2", "3 / 4")
    rows = [("Group A", [("—", "5 / 6"), local, local])]
    table = score_table("Группа", rows)
    assert "Статья (валидация)" not in table[0]
    assert table[-1].split(" | ")[1] == "5 / 6"

    rows.append(("Group B", [("7 / —", "8 / 9"), local, local]))
    table = score_table("Группа", rows)
    assert "Статья (валидация)" in table[0]
    assert table[-2].split(" | ")[1:3] == ["—", "5 / 6"]
    assert table[-1].split(" | ")[1:3] == ["7 / —", "8 / 9"]


def test_group_row_shows_models_weights_and_filters_but_total_contains_only_metrics():
    data = pd.DataFrame([dict(
        group="Batch 1", validation_rows=2, paper_model="PIKAN", table=None, source=None, scope=None,
        paper_rmse_pp=None, paper_mape_pct=None, our_val_rmse=1., our_val_mape=2., our_rmse=3., our_mape=4.,
        single_model="ridge", single_filter="center7", single_val_rmse=2., single_val_mape=3., single_rmse=4., single_mape=5.,
    )])
    recipes = {"Batch 1": "`PLS + RBF` 60% + `ridge` 40%<br>Холт (3)"}
    lines = dataset_table(data, recipes)
    group, total = lines[-2:]
    cells = group.strip("| ").split(" | ")
    assert cells[1].endswith("<br>PIKAN")
    assert cells[3].endswith("<br>`PLS + RBF` 60%<br>`ridge` 40%<br>Холт (3)")
    assert cells[5].endswith("<br>`ridge`<br>Фильтр `center7`")
    assert "**Итого**" in total and "<br>" not in total

    readme = dataset_table(data, recipes, collapsible=True)
    assert readme[0] == "<details>" and readme[-1] == "</details>"
    header, _, group, total = [line for line in readme if line.startswith("|")]
    headings = header.strip("| ").split(" | ")
    cells = dict(zip(headings, group.strip("| ").split(" | "), strict=True))
    assert cells["Ансамбль (тест)"] == "**3,0000** / **4,0000**"
    assert cells["Состав ансамбля и веса"] == "`PLS + RBF` 60%<br>`ridge` 40%<br>Холт (3)"
    assert total.endswith("| — |")
