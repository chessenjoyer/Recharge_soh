"""Collect completed online refits, verify old metrics and match author rows before release."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare_online_authors import ONLINE_MODEL, compare
from soh.sequence_models import FAMILIES
from benchmarks.update_blend_readme import mark_lowest
from results_analysis_code.article_tables import blend_text, display_weights, number
from results_analysis_code.peng_plot import plot_current_peng
from soh.metrics import summarize
from soh.constants import LIU_COHORTS, PROCESSED_RESULTS, TABLE71_BLENDS_NAMES
from soh.yohannes.chemistry_data import FOLDERS

METRICS = ["macro_rmse_pp","macro_mape_pct"]


def report(args):
    papers = args.published
    peng = pd.read_csv(papers/"full_suite/peng_article_refit.csv")
    matched = pd.read_csv(papers/"full_suite/online_authors.csv")
    pgkan = pd.read_csv(papers/"author_refit/pgkan_online.csv").set_index("group")
    yoh = pd.read_csv(papers/"yohannes_chemistries/refit_blend.csv").set_index(["dataset","mode"])
    challenge = pd.read_csv(PROCESSED_RESULTS/"peng_online_challenge/similarity_comparison.csv").set_index("unit")
    chemistry_dirs = {label:group if dataset=="TJU" else None for label,(dataset,_,group,_) in zip(TABLE71_BLENDS_NAMES,LIU_COHORTS,strict=True)}
    records, curves, all_individual = [],[],[]

    def add(title,group,model,author,old,new,plan,rows,paper_rmse=None):
        weights = display_weights(plan)
        if len(weights)+sum(k.startswith("tabm_") for k in weights)>5 or not np.isclose(sum(weights.values()),1):
            raise ValueError("Invalid final blend")
        records.append(dict(protocol=title,group=group,author_model=model,author_rmse=author[0],author_mape=author[1],
                            previous_rmse=old[0],previous_mape=old[1],our_rmse=new[0],our_mape=new[1],rows=rows,
                            author_paper_rmse=paper_rmse,weights=json.dumps(weights,ensure_ascii=False),
                            span=plan.get("span",1)))

    for r in peng.itertuples():
        u=r.unit
        folder=args.peng/u
        plan=json.loads((folder/"blend.json").read_bytes())
        source=args.reference/u
        inp=pd.read_csv(folder/"by_seed.csv")
        if not inp.groupby("model").seed.apply(lambda s:sorted(s)==list(range(5))).all():
            raise ValueError("Incomplete Peng seeds")
        agg=inp.groupby("model")[METRICS].median()
        np.testing.assert_allclose(agg.loc["incumbent"],[r.tabm_stack_rmse_pp,r.tabm_stack_mape_pct],rtol=0,atol=1e-6)
        add("Peng · online",u,r.paper_model,(r.refit_rmse_pp,r.refit_mape_pct),agg.loc["incumbent"].tolist(),
            agg.loc["selected"].tolist(),plan,r.test_cycles,r.paper_rmse_pp)
        curves.append(pd.read_csv((args.first_run if u=="XJTU-2C" and args.first_run else folder)/"curve.csv").assign(protocol="Peng",group=u))
        all_individual.append(inp.assign(protocol="Peng",group=u))
        frame=pd.read_csv(folder/"test_predictions.csv.gz").rename(columns={"original_row":"cycle","selected":ONLINE_MODEL})
        for row in matched[(matched.online_unit==u)&matched.author.isin(["liu","wang"])].itertuples():
            relative=f"{row.author}/{row.group}/seed_42/predictions.csv.gz"
            paths = [args.originals/relative] if (args.originals/relative).is_file() else args.originals.glob("full_20261201*/"+relative)
            pathlist=[f.parent for f in paths
                      if json.loads((f.parent/"protocol.json").read_bytes())["device"]==row.author_device]
            if len(pathlist)!=1:
                raise ValueError(f"Expected one author prediction file: {row.author} {row.group} {pathlist}")
            compared=compare(pathlist[0],source,folder,row.group,frame,dict(cell_bagged=plan["weights"],tabm="tabm_raw"),
                             chemistry_dirs[row.group])
            if not compared["scored"] or compared["shared_rows"]!=row.shared_rows:
                raise ValueError("Different author rows")
            np.testing.assert_allclose([compared["author_rmse_pp"],compared["author_mape_pct"]],
                                       [row.author_rmse_pp,row.author_mape_pct],atol=1e-6,rtol=0)
            title,model=("Liu PIKAN · online","PIKAN (opt)") if row.author=="liu" else ("Wang PINN · online","PINN4SOH")
            add(title,row.group,model,(row.author_rmse_pp,row.author_mape_pct),(row.online_rmse_pp,row.online_mape_pct),
                (compared["online_rmse_pp"],compared["online_mape_pct"]),plan,row.shared_rows)
        if u in challenge.index:
            f=args.followup/u
            p=json.loads((f/"blend.json").read_bytes())
            a=pd.read_csv(f/"by_seed.csv").groupby("model")[METRICS].median()
            ref=challenge.loc[u]
            np.testing.assert_allclose(a.loc["incumbent"],[ref.new_macro_rmse_pp,ref.new_macro_mape_pct],atol=1e-6,rtol=0)
            add("Peng · с учётом сходства",u,r.paper_model,(r.refit_rmse_pp,r.refit_mape_pct),a.loc["incumbent"].tolist(),
                a.loc["selected"].tolist(),p,r.test_cycles,r.paper_rmse_pp)
    for u,r in pgkan.iterrows():
        folder=args.pgkan/u
        p=json.loads((folder/"blend.json").read_bytes())
        m=pd.read_csv(folder/"test.csv").set_index("model")
        np.testing.assert_allclose(m.loc["incumbent",METRICS].to_numpy(float),[r.online_rmse_pp,r.online_mape_pct],atol=3e-5,rtol=0)
        np.testing.assert_allclose(m.loc["prediction",METRICS].to_numpy(float),[r.author_rmse_pp,r.author_mape_pct],atol=1e-6,rtol=0)
        add("Zhao PGKAN · online",u,"PGKAN",(r.author_rmse_pp,r.author_mape_pct),(r.online_rmse_pp,r.online_mape_pct),
            m.loc["selected",METRICS].tolist(),p,int(m.loc["selected","scored_rows"]))
        curves.append(pd.read_csv(folder/"curve.csv").assign(protocol="PGKAN",group=u))
        all_individual.append(m.reset_index().assign(protocol="PGKAN",group=u,seed=0))
    checkpoints=pd.read_csv(args.liu_checkpoint)
    full_reference=pd.read_csv(papers/"full_suite/matched_liu_checkpoint.csv")
    for label,case in checkpoints.groupby("label",sort=False):
        # The PGKAN MIT and HUST entries reuse the same saved online fits from the matched-mode run.
        shared=label in ("MIT","HUST") and not (args.matched/label/"test.csv").exists()
        folder=(args.pgkan if shared else args.matched)/label
        p=json.loads((folder/"blend.json").read_bytes())
        pred=pd.read_csv(folder/"predictions.csv.gz").set_index(["cell","cycle"],verify_integrity=True)
        ref=case.set_index(["cell","cycle"],verify_integrity=True)
        if not pred.index.sort_values().equals(ref.index.sort_values()):
            raise ValueError(f"Refit on the dedicated Liu split for {label}; prediction keys differ")
        pred=pred.loc[ref.index]
        np.testing.assert_allclose(ref.target,pred.target,rtol=0,atol=2.5e-7)
        cells=ref.index.get_level_values("cell").to_numpy()
        def metrics(values):
            result,_=summarize(cells,ref.target.to_numpy(),values.to_numpy())
            return [result[k] for k in METRICS]
        old=metrics(pred.incumbent)
        baseline=full_reference[(full_reference.group==label)&(full_reference.model=="ReCharge blend")&(full_reference["mode"]=="online")]
        np.testing.assert_allclose(old,baseline[METRICS].iloc[0],atol=3e-5,rtol=0)
        add("Liu PIKAN (архив) · online",label,"PIKAN (чекпойнт)",metrics(ref.raw),old,metrics(pred.selected),p,len(ref))
        curves.append(pd.read_csv(folder/"curve.csv").assign(protocol="Liu (архив)",group=label))
        all_individual.append(pd.read_csv(folder/"test.csv").query("model != 'prediction'").assign(protocol="Liu (архив)",group=label,seed=0))
    for u in FOLDERS:
        for mode,desc in (("online","до заряда"),("after_charge","после заряда")):
            folder=args.yohannes/u/mode
            p=json.loads((folder/"blend.json").read_bytes())
            m=pd.read_csv(folder/"test.csv").set_index("model")
            r=yoh.loc[u,mode]
            np.testing.assert_allclose(m.loc["incumbent",["rmse_pp","mape_pct"]].to_numpy(float),[r.rmse_pp,r.mape_pct],atol=3e-5,rtol=0)
            title=f"Yohannes · online · {desc}"
            add(title,u,"IAW-PI-EKAN (повтор)",(r.pi_rmse_pp,r.pi_mape_pct),(r.rmse_pp,r.mape_pct),
                m.loc["selected",["rmse_pp","mape_pct"]].tolist(),p,int(r.rows))
            curves.append(pd.read_csv(folder/"curve.csv").assign(protocol=title,group=u))
            all_individual.append(m.reset_index().rename(columns={"rmse_pp":METRICS[0],"mape_pct":METRICS[1]}).assign(protocol=title,group=u,seed=0))
    data=pd.DataFrame(records)
    metrics_columns = ["author_rmse","author_mape","previous_rmse","previous_mape","our_rmse","our_mape"]
    if len(data)!=70 or data.duplicated(["protocol","group"]).any() or not np.isfinite(data[metrics_columns]).all().all():
        raise ValueError("Incomplete online comparisons")
    capacity = pd.concat(curves,ignore_index=True)
    for key, group in capacity.groupby(["protocol","group"]):
        if set(group.family) != set(FAMILIES):
            raise ValueError(f"Missing model family for {key}")
        for family, rows in group.groupby("family"):
            rows = rows.sort_values("budget")
            budgets = rows.budget.to_numpy()
            if budgets[0] != 20_000 or not np.array_equal(budgets[1:], 2*budgets[:-1]):
                raise ValueError(f"Incomplete parameter budgets for {key}, {family}")
            if rows.doublings_without_gain.iloc[-1] != 2:
                raise ValueError(f"Unfinished capacity search for {key}, {family}")
    args.output.mkdir(exist_ok=True,parents=True)
    data.to_csv(args.output/"comparisons.csv",index=False)
    capacity.to_csv(args.output/"capacity_curves.csv",index=False)
    pd.concat(all_individual).to_csv(args.output/"models.csv",index=False)
    markdown(data,capacity,args.output/"README.md")
    plot_changes(data,args.output/"rmse_change.png")
    plot_current_peng(data,args.output/"peng_current.png")


def plot_changes(data,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from soh.release.plot_style import paper_style

    panels = [
        ("Peng",["Peng · online"]),
        ("Zhao",["Zhao PGKAN · online"]),
        ("Yohannes",["Yohannes · online · до заряда","Yohannes · online · после заряда"]),
    ]
    with paper_style():
        fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
        for ax,(title,protocols) in zip(axes,panels,strict=True):
            for i,protocol in enumerate(protocols):
                rows=data[data.protocol==protocol]
                change=100*(1-rows.our_rmse/rows.previous_rmse)
                positions=np.arange(len(rows)) if len(protocols)==1 else np.arange(len(rows))+(i-.5)*.28
                label=protocol.split(" · ")[-1] if len(protocols)>1 else None
                ax.scatter(change,positions,s=28,marker=("o","^")[i],label=label)
            ax.set_yticks(np.arange(len(rows)),rows.group)
            ax.axvline(0,color=".4",lw=.8)
            ax.grid(axis="x",alpha=.3)
            ax.invert_yaxis()
            ax.set_title(title)
            ax.set_xlabel("Снижение тестовой RMSE, %")
            if len(protocols)>1:
                ax.legend(loc="best",fontsize=8)
        fig.savefig(path)
        plt.close(fig)


def markdown(data,capacity,path):
    lines=["# Online · подбор размера сетей и пересчёт ансамблей","",
           "На каждом исходном разбиении проверены LSTM, GRU, Transformer, KAN и PI-KAN. Окно содержит десять доступных наблюдений одной ячейки. Ширина выбрана на валидационных батареях. Поиск начинался с 20 тыс. параметров и останавливался после двух удвоений без снижения геометрического среднего RMSE и MAPE на 2%. Максимальный размер зависит от группы. Веса и состав до пяти компонентов зафиксированы до оценки теста.","",
           "PI-KAN в составе ReCharge использует сплайновые слои KAN из репозитория Liu, вспомогательную сеть динамики и физические штрафы. Строка «PIKAN (opt)» в колонке авторов соответствует отдельно обученной оригинальной сети Liu. У TabPFN используются фиксированные предобученные веса. Публичные тестовые батареи уже исследовались командой до текущего эксперимента.","",
           "Для Peng использованы прежние три фолда, контекст до 2 048 меток и пять тестовых запусков. Liu и Wang используют те же прогнозы ReCharge на пересечении с авторскими циклами. Для четырёх групп PGKAN проведено отдельное обучение на разбиениях Zhao. У Yohannes были отложены отдельные ячейки для валидации, оценка проведена до и после текущего заряда. Для новых сетей на протоколах Zhao и Yohannes в каждой обучающей выборке брали до 2 048 меток с seed 0. Прежние модели сохранены со своими настройками. Веса по Peng и PGKAN выбирались с одинаковым вкладом ячеек. В финальных метриках Yohannes одинаковый вес у циклов.","",
           "Пара значений — RMSE в п.п. SoH и MAPE в процентах. Для Peng в колонке автора приведён локальный повтор победителя таблицы 10, для Yohannes — повтор IAW-PI-EKAN на соответствующем входе. Сводка использует равные веса групп. Одни и те же циклы могут встречаться в нескольких протоколах.","",
           "| Протокол | Группы | Обе ниже прежнего | Обе выше прежнего | Без изменения | Другой исход | Прежний ансамбль | Новый ансамбль |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def pair(row,prefix):
        return number(row[prefix+"_rmse"])+" / "+number(row[prefix+"_mape"])
    for name,rows in data.groupby("protocol",sort=False):
        delta=rows[["our_rmse","our_mape"]].to_numpy()-rows[["previous_rmse","previous_mape"]].to_numpy()
        win=(delta < -1e-6).all(axis=1).sum()
        lost=(delta > 1e-6).all(axis=1).sum()
        tie=(abs(delta)<=1e-6).all(axis=1).sum()
        means=rows.mean(numeric_only=True)
        old,new=mark_lowest(pair(means,"previous"),pair(means,"our"))
        lines.append(f"| {name} | {len(rows)} | {win} | {lost} | {tie} | {len(rows)-win-lost-tie} | {old} | {new} |")
    lines+=["","![Изменение RMSE относительно исходного ансамбля, положительное значение означает улучшение](rmse_change.png)"]
    # Archived Liu MIT/HUST reuse the same source folds and searches as Zhao.
    distinct = capacity[~((capacity.protocol == "Liu (архив)") & capacity.group.isin(["MIT","HUST"]))]
    search = ["protocol","group","family"]
    best = distinct.loc[distinct.groupby(search).score.idxmin()]
    lines+=["","## Какой размер выбирала валидация","",
            f"На {len(best)//len(FAMILIES)} разбиениях и вариантах входа проверено {len(distinct)} сочетаний семейства и размера. В таблице указано фактическое число обучаемых параметров, включая вспомогательную сеть PI-KAN. Медиана взята по победителям внутри каждого семейства. Повторные сравнения тех же прогнозов с другими авторами учтены один раз.","",
            "| Семейство | Проверено размеров суммарно | Минимальный выбранный | Медианный выбранный | Максимальный выбранный |",
            "|---|---:|---:|---:|---:|"]
    for family, selected in best.groupby("family",sort=True):
        p = selected.parameters
        label = {"lstm":"LSTM","gru":"GRU","kan":"KAN","kan_pi":"PI-KAN","transformer":"Transformer"}[family]
        lines.append(f"| {label} | {(distinct.family==family).sum()} | {p.min():,} | {p.median():,.0f} | {p.max():,} |".replace(","," "))
    for name,rows in data.groupby("protocol",sort=False):
        lines+=["","## "+name,"","| Группа | Модель авторов | Автор | Прежний ансамбль | Новый ансамбль | Состав нового ансамбля |","|---|---|---:|---:|---:|---|"]
        for _,r in rows.iterrows():
            metrics=" | ".join(mark_lowest(*(pair(r,k) for k in ("author","previous","our"))))
            blend=blend_text(json.loads(r.weights))
            if r.span>1:
                blend+=f", причинное сглаживание EMA (span {r.span})"
            lines.append(f"| {r.group} | {r.author_model} | {metrics} | {blend} |")
    lines+=["","Для отдельного опыта с архивом Liu проверены все 11 групп на исходных циклах чекпойнта. Для MIT и HUST могут использоваться те же прогнозы online-ансамбля, что и у Zhao. Перед пересчётом проверяются все пары «батарея, цикл» и совпадение SoH. Историческая таблица абляции нормировки в основном README сохраняет исходный общий пул моделей для сравнения трёх режимов.","","[Метрики и веса](comparisons.csv) · [Все проверенные размеры](capacity_curves.csv) · [Одиночные модели и ансамбли](models.csv) · [Подбор на XJTU-2C](../peng_capacity_plateau/README.md)"]
    path.write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("peng","pgkan","matched","liu-checkpoint","yohannes","followup","originals","reference","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--first-run",type=Path)
    parser.add_argument("--published",type=Path,default=PROCESSED_RESULTS)
    report(parser.parse_args())
