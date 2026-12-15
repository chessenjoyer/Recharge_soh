"""Rebuild the diagnostic figure from the published Peng test scores."""
from pathlib import Path

import numpy as np
import pandas as pd

from soh.constants import PROCESSED_RESULTS
from soh.release.plot_style import paper_style


MODELS = {
    "exposure_without_recovery": "Без обратимой поправки",
    "exposure_unconstrained": "Без ограничения скорости",
    "exposure_damage_alone": "Неотрицательная скорость",
    "neural_exposure_alone": "Нейросеть с накоплением потери",
    "PIKAN_opt": "PIKAN_opt (Liu)",
    "additive_charge_gp_alone": "GP с постоянным средним",
    "physical_mean_gp_alone": "GP с физическим средним",
}
MEASURES = ("macro_rmse_pp", "macro_mape_pct")


def chart_data(root):
    run = root / "peng_physics_final"
    liu = root / "peng_liu_online_early_stopping"
    groups = pd.read_csv(run / "comparison.csv").set_index("group", verify_integrity=True)
    previous = pd.read_csv(root / "peng_online_refinement/comparison.csv").set_index("group").loc[groups.index]
    damage = pd.read_csv(root / "peng_damage_filter/by_group.csv")
    base = damage.query("method=='base'").set_index("group").loc[groups.index]
    np.testing.assert_allclose(base[list(MEASURES)], previous[["selected_rmse","selected_mape"]], atol=2e-6, rtol=0)
    filtered = damage.query("method=='selected'").set_index("group").loc[groups.index]
    filtered = filtered.rename(columns=dict(zip(MEASURES, ("selected_rmse","selected_mape"))))
    original = pd.read_csv(liu / "by_seed.csv").query("model == 'PIKAN_opt'").rename(columns={"model":"method"})
    evaluated = pd.read_csv(run / "by_seed.csv")
    all_scores = pd.concat([original, evaluated.loc[evaluated.method.isin(MODELS)]])
    index = ["group", "seed"]
    expected = original.set_index(index, verify_integrity=True).scored_rows.sort_index()
    if len(groups) != 11 or len(expected) != 55:
        raise ValueError("Expected 11 battery groups and five test runs per group")
    for name in MODELS:
        observed = all_scores.loc[all_scores.method == name].set_index(index, verify_integrity=True).scored_rows
        pd.testing.assert_series_equal(observed.sort_index(), expected)
    medians = all_scores.groupby(["method","group"])[list(MEASURES)].median()
    archived = pd.read_csv(liu / "models.csv").query("model == 'PIKAN_opt'").set_index("group")
    np.testing.assert_allclose(medians.loc["PIKAN_opt"], archived.loc[medians.loc["PIKAN_opt"].index, list(MEASURES)])
    for name in set(MODELS)-{"PIKAN_opt"}:
        np.testing.assert_allclose(medians.loc[name].loc[groups.index],
                                   groups[[name+"_rmse",name+"_mape"]])
    return medians, groups, previous, filtered


def render(root=PROCESSED_RESULTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    root = Path(root)
    medians, groups, previous, filtered = chart_data(root)
    means = medians.groupby(level="method").mean().loc[list(MODELS)]
    ratios = (medians.loc["physical_mean_gp_alone"].loc[groups.index]
              / medians.loc["additive_charge_gp_alone"].loc[groups.index])
    dark, teal, ochre = "#303d44", "#156e73", "#a24a24"
    def display(value, digits=2):
        return f"{value:.{digits}f}".replace(".", ",")
    with paper_style():
        fig = plt.figure(figsize=(11.7, 6.1))
        fig.text(.035,.949,"Физические ограничения и ошибка оценки SoH",fontsize=17,weight="bold",color=dark)
        fig.text(.035,.902,"Тест Peng, 11 групп. Для каждой группы — медиана пяти запусков; группы имеют равный вес.",fontsize=10,color=dark)
        fig.text(.035,.825,"Отдельные модели",fontsize=13,weight="bold",color=dark)
        fig.text(.655,.825,"Вклад физического среднего GP",fontsize=13,weight="bold",color=dark)

        y = np.arange(len(means))
        for i,(metric,title) in enumerate(zip(MEASURES,["RMSE, п.п. SoH","MAPE, %"])):
            ax = fig.add_axes([.245 + .187*i,.295,.154,.446])
            vals = means[metric].to_numpy()
            colors = [teal if n=="physical_mean_gp_alone" else dark for n in MODELS]
            ax.hlines(y, 0, vals, color="#b4c6c8",lw=1.5)
            ax.scatter(vals,y,c=colors,s=25,zorder=3)
            for value, pos in zip(vals,y):
                ax.annotate(display(value),(value,pos),xytext=(5,0),textcoords="offset points",
                            va="center",fontsize=8,color=dark)
            ax.set(ylim=(len(means)-.5,-.5),xlim=(0,vals.max()*1.34),xlabel=title)
            ax.set_yticks(y,list(MODELS.values()) if i==0 else [""]*len(y),fontsize=8.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis="x",alpha=.12)
            for side in ("left","top","right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y",which="both",length=0,left=False,right=False)
            ax.tick_params(axis="x",which="both",top=False)

        ax = fig.add_axes([.769,.28,.202,.475])
        yy = np.arange(len(ratios))
        ax.axvline(1,color="#7c8889",lw=.8,ls="--")
        for series,offset,label,marker,color in zip(MEASURES,[-.12,.12],["RMSE","MAPE"],["o","s"],[teal,ochre]):
            ax.scatter(ratios[series],yy+offset,s=18,marker=marker,label=label,color=color)
        lo = min(1.,ratios.to_numpy().min()) / 1.12
        hi = max(1.,ratios.to_numpy().max()) * 1.12
        ax.set_xscale("log",base=2)
        ax.set(xlim=(lo,hi),ylim=(len(yy)-.5,-.5),xlabel="Отношение ошибок")
        ticks = 2.**np.arange(np.ceil(np.log2(lo)), np.floor(np.log2(hi))+1)
        ax.set_xticks(ticks,[f"{tick:g}×" for tick in ticks])
        ax.set_yticks(yy,ratios.index,fontsize=8)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=2,frameon=False,fontsize=8)
        ax.grid(axis="y",alpha=.10)
        for side in ("left","top","right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y",which="both",length=0,left=False,right=False)
        ax.tick_params(axis="x",which="both",top=False)

        fig.text(.035,.183,"Ансамбли на тех же батареях",weight="bold",fontsize=11,color=dark)
        for x,label,row,key in [
            (.035,"Peng, повтор",groups,"author"),
            (.213,"Прежний подбор",previous,"selected"),
            (.424,"Подбор с физическими моделями",groups,"selected"),
            (.706,"Ансамбль с двухкомпонентным фильтром",filtered,"selected"),
        ]:
            values = [display(row[key+"_"+metric].mean(),4) for metric in ("rmse","mape")]
            fig.text(x,.139,label,fontsize=9,color=dark)
            fig.text(x,.096," / ".join(values),fontsize=12,weight="bold",color=dark)
        fig.text(.035,.036,"Внизу — RMSE (п.п. SoH) / MAPE (%). Справа — ошибка GP с физическим средним, делённая на ошибку GP с постоянным средним. Ядро одинаковое.",fontsize=8.0,color=dark)
        fig.savefig(root / "peng_physics_final/physics_diagnostic.png", facecolor="white",bbox_inches=None)
        plt.close(fig)


if __name__ == "__main__":
    render()
