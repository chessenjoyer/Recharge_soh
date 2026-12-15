# Ноутбуки ReCharge

Начните с [Compare_SoH.ipynb](Compare_SoH.ipynb). В нём можно выбрать статью и группу батарей, увидеть состав ансамбля и проверить, где ниже RMSE и MAPE.

| Что разобрать | Ноутбук | Что выполняют ячейки |
|---|---|---|
| Сравнение со всеми пятью работами | [Compare_SoH](Compare_SoH.ipynb) | Читают опубликованные в репозитории таблицы, рассчитывают разницу ошибок и число групп, где обе ошибки ниже. |
| Разбиения Liu и таблица 7.1 PIKAN | [PIKAN_table_7_1](PIKAN_table_7_1.ipynb) | Восстанавливают сравнение из сохранённых данных. Для обучения тех же моделей используйте [инструкцию по переобучению](../benchmarks/README.md#полное-переобучение). |
| Какие данные и метрики использовали Liu, Wang, Zhao и Yohannes | [Author_refits](Author_refits.ipynb) | Показывают сохранённые результаты обучения. По флагу заново обучают выбранную сеть и рассчитывают её метрики. |
| Как обучить Ridge и проверить поправку бустинга на XJTU-2C | [Peng_Ridge_boosting](Peng_Ridge_boosting.ipynb) | Показывают исходный CSV, обучают регрессоры, выбирают вес на валидации и сверяют четыре результата с опубликованными значениями. |

## Запуск

Из корня репозитория выполните:

```shell
python -m pip install -e ".[notebook]"
python -m jupyterlab Notebooks
```

Выберите ядро установленного окружения и выполните ячейки сверху вниз. Для чтения сохранённых сравнений в Compare_SoH и Author_refits достаточно клона репозитория.

## Peng

Для ноутбука с обучением нужны авторские данные и сохранённые контексты предыдущих прогонов. В `artifacts/article_sources/` должны лежать `peng_srl_soh` и `wang_pinn4soh_full/data`. После [полного прогона](../benchmarks/README.md) задайте `RECHARGE_PENG_RUN` — путь к каталогу, где лежат результаты этапов `peng`, `tabm` и `peng_neural`. При работе с исходными сохранёнными прогонами ReCharge загрузчик сам найдёт три именованных каталога в `artifacts`.

Если данные лежат вне репозитория, перед запуском Jupyter укажите их расположение. Пример для PowerShell:

```powershell
$env:RECHARGE_ARTIFACTS = (Resolve-Path ./artifacts).Path
$env:RECHARGE_PENG_RUN = (Resolve-Path ./artifacts/full_run).Path
python -m jupyterlab Notebooks/Peng_Ridge_boosting.ipynb
```

## От исходных данных до сравнения

| Протокол | Подготовка данных | Обучение | Результаты |
|---|---|---|---|
| Liu PIKAN | [Батареи и циклы таблицы 7.1](../soh/liu/pikan_table71.py) | [Повторное обучение ансамблей](../soh/release/refit_liu.py) | [11 групп](../processed_results/full_refit/liu.csv) |
| Wang PINN4SOH | [Загрузчик автора и проверка разбиения](../benchmarks/train_author_soh.py) | [Обучение до лучшей валидационной эпохи](../benchmarks/train_author_soh.py) | [Сравнение на общих циклах](../processed_results/full_suite/online_authors.csv) |
| Peng | [Чтение CSV, признаки и разбиения](../soh/peng/data.py) | [Подбор моделей](../benchmarks/peng_tuned.py) · [Подбор ансамбля](../benchmarks/peng_online_neural_blends.py) | [Протокол и таблицы](../processed_results/online_neural_blends/README.md) |
| Zhao PGKAN | [Разбиения Zhao](../benchmarks/pgkan_online.py) | [Авторская сеть](../benchmarks/train_author_soh.py) · [Ансамбли](../benchmarks/pgkan_neural_blends.py) | [Метрики четырёх групп](../processed_results/online_neural_blends/comparisons.csv) |
| Yohannes IAW-PI-EKAN | [Наборы по составу ячеек](../soh/yohannes/all_chemistries.py) | [Авторская сеть](../soh/yohannes/refit_chemistry_checkpoints.py) · [Ансамбли](../benchmarks/yohannes_online_neural_blends.py) | [Сравнения до и после заряда](../processed_results/yohannes_chemistries/README.md) |
