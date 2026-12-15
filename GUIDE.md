# Как работать с ReCharge

Начните с [установки и подготовки данных](README.md#воспроизведение). Все команды ниже выполняются из корня репозитория.

| Задача | Команда | Что получите |
|---|---|---|
| Пересчитать опубликованные метрики | `python -m benchmarks.reproduce` | Сравнение со статьями, метрики на тестовых батареях XJTU и результаты выбора ансамбля для каждой группы Peng в `runs/reproduced/`. |
| Посмотреть результаты без обучения | `python -m benchmarks.summary --table final` | Сравнение с таблицей 7.1 Liu по 11 группам. Для Peng откройте [готовые таблицы](README.md#recharge-и-результаты-статей). |
| Повторить раздельный отбор ансамблей Peng | `python -m benchmarks.peng_online_selection --output runs/peng_selection` | Для каждой из 11 групп скрипт выбирает ансамбль на валидации и с этими весами рассчитывает тестовые метрики. [Источники и команды](benchmarks/README.md#итоговый-прогон-peng) |
| Пересчитать тестовые метрики общего ансамбля XJTU | `python -m experiments.xjtu_capacity.heldout --output runs/xjtu_heldout` | Шесть режимов, 13 тестовых батарей. Пересчёт по сохранённым прогнозам и весам. [Как переобучить компоненты](experiments/xjtu_capacity/README.md) |
| Проверить сохранённые результаты | `python -m benchmarks.check_release` | Сверка разбиений, таблиц и снимка ноутбука. |
| Обновить таблицы в README и BENCHMARKS из сохранённых результатов | `python -m benchmarks.update_blend_readme` | Валидация по всем циклам, тест по протоколу статьи, лучший одиночный кандидат и ансамбль. Добавьте `--check` для проверки без записи. |
| Обучить обе CNN и повторить блендинг на 11 группах Peng | `python -m benchmarks.peng_cnn_blend --artifacts artifacts --train-cnn` | Обучение сетей, фиксация весов по валидации, оценка пяти тестовых запусков. [Алгоритм, исходные файлы и варианты запуска](processed_results/peng_cnn_blend/README.md) |
| Сравнить валидацию и тест | [Метрики по группам](README.md#метрики-и-ансамбли-по-датасетам) | В каждой паре сначала RMSE, затем MAPE. В таблице указана одиночная модель, выбранная на валидации. |
| Разобрать ошибки CNN на 3C и satellite | [Пять команд от обучения до оценки](processed_results/peng_cnn_stability/README.md#как-воспроизвести) | Ошибки по отдельным батареям, внутренний выбор эпох и проверка устойчивости весов. |
| Посмотреть этапы полного запуска | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --list` | Последовательность команд и фактические пути к данным. |
| Запустить основной пайплайн | `python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda` | Обучение, оценка, таблицы и логи отдельных этапов. Требуются локальные данные и веса авторов. |
| Переобучить зафиксированные модели Liu и Yohannes | `python -m benchmarks.refit --output artifacts/full_refit` | Модели с выбранными параметрами и их метрики после повторного обучения. [Требования к артефактам](benchmarks/README.md#полное-переобучение) |

## Структура репозитория

| Каталог | Назначение |
|---|---|
| `benchmarks/` | Команды обучения, оценки и проверки. Главная точка входа — `full_run.py`. |
| `soh/` | Переиспользуемые загрузчики, признаки, модели и метрики. Подкаталоги `liu`, `peng`, `xjtu`, `yohannes` содержат реализации исследовательских методов, `release` — воспроизведение опубликованных результатов. |
| `Model/recharge_baseline/`, `dataloader/` | Исходные бейзлайны и подготовка авторских источников. |
| `results_analysis_code/` | Генераторы таблиц, графиков и отчёта. |
| `tests/` | Проверки разбиений, преобразований и воспроизводимости. |
| `processed_results/`, `Notebooks/` | Сохранённые результаты и ноутбуки для обучения и сравнения. |

[Указатель всех Python-файлов по каталогам](PYTHON_FILES.md)

## В каком порядке читать код

В [сравнении 11 групп Peng](processed_results/peng_online_selection/README.md) показаны ансамбли и их ошибки. Команда `python -m benchmarks.peng_online_selection` повторяет подбор и расчёт тестовых метрик по сохранённым прогнозам. Команда `python -m results_analysis_code.plot_peng_selection` строит график изменений RMSE и MAPE относительно исходного ансамбля.

Чтобы повторить обучение и расчёты восьми семейств, укажите корень подготовленных архивов базовых прогнозов вместо `artifacts`:

```bash
python -m benchmarks.peng_conditional_blend --artifacts artifacts
python -m benchmarks.peng_innovation_filter --artifacts artifacts
python -m benchmarks.peng_charge_partition --artifacts artifacts
python -m benchmarks.peng_health_marker --artifacts artifacts
python -m benchmarks.peng_increment_observer --artifacts artifacts
python -m benchmarks.peng_robust_boost --family shape --artifacts artifacts
python -m benchmarks.peng_robust_boost --family within --artifacts artifacts
python -m benchmarks.peng_robust_boost --family mixup --artifacts artifacts
python -m benchmarks.peng_online_selection
```

[Эксперимент с физическими моделями](processed_results/peng_physics_final/README.md) использует разбиение Peng. Столбцы `selected_rmse` и `selected_mape` в [сводной таблице](processed_results/peng_physics_final/comparison.csv) относятся к варианту, выбранному на валидации. Столбцы с `_alone` показывают, как каждый регрессор работает самостоятельно.

| Шаг | Файл | Что смотреть |
|---|---|---|
| 1. Загрузить данные ячеек | [data.py](soh/peng/data.py) | `read_cells` оставляет строки, в которых все признаки заряда имеют конечные значения. `targets` отдельно читает ёмкость и делит её на номинальную. `training_context` сверяет выбранные обучающие строки с протоколом Peng. |
| 2. Получить признаки и базовый прогноз | [exposure.py](soh/peng/exposure.py) | `fit_regimes` находит восемь режимов заряда на обучающей выборке. `design` накапливает по циклам веса принадлежности к каждому режиму и вычисляет отклонения признаков от их скользящего среднего. `fit_coefficients` подбирает неотрицательные скорости необратимой потери ёмкости. |
| 3. Сравнить физические модели | [neural_exposure.py](soh/peng/neural_exposure.py) · [physical_gp.py](soh/peng/physical_gp.py) | `DamageNet` корректирует скорости деградации по признакам первого заряда и добавляет знакопеременную поправку. `exposure_prior` задаёт средний прогноз для гауссовского процесса. |
| 4. Выбрать вариант | [peng_refinement.py](benchmarks/peng_refinement.py) | `select` сравнивает модели, смеси, поправки и наблюдатель на валидационных батареях. `run` сохраняет выбор сразу для всех групп в `plans.json`, затем передаёт его в `score_group`. |
| Проверить физический фильтр | [damage_filter.py](soh/peng/damage_filter.py) · [peng_damage_filter.py](benchmarks/peng_damage_filter.py) | `states` разделяет прогноз на убывающий уровень и временное отклонение. Решение о применении фильтра принимается отдельно для каждой группы. [Две команды для повторения](benchmarks/README.md#физические-модели-и-фильтр-peng) |
| 5. Проверить результат | [metrics.py](soh/metrics.py) · [сохранённые ошибки каждого запуска](processed_results/peng_physics_final/by_seed.csv) | `summarize` вычисляет RMSE и MAPE отдельно по каждой батарее, затем усредняет. Для группы в отчёт идёт медиана пяти запусков. |

Работу с исходными строками в интерактивном режиме показывает [ноутбук Peng с Ridge и бустингом](Notebooks/Peng_Ridge_boosting.ipynb). Для эксперимента с физическими моделями используйте [команды обучения и оценки фильтра](benchmarks/README.md#физические-модели-и-фильтр-peng).

Для полного запуска нужны [full_run.py](benchmarks/full_run.py) и [список этапов](benchmarks/stages.py). Для подготовки отчёта используются [сводные таблицы статей](results_analysis_code/article_tables.py) и [генератор Word](results_analysis_code/supervisor_report.py).

## Отдельные эксперименты

### Как пересчитать валидационные таблицы

Числа из журнала и приложения хранятся в [реестре опубликованных метрик](processed_results/selections/published_article_metrics.csv). Для каждой строки указаны работа, таблица, единицы после перевода и допустимость прямого сравнения. Чтобы проверить, например, XJTU-2C у Peng, откройте [таблицу 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010): G-Hist даёт 0,00830 в долях SoH, то есть 0,830 п.п. Точность повтора кода на тех же батареях можно проверить по [отдельным результатам](processed_results/full_suite/peng_article_refit.csv).

Команда `python -m benchmarks.update_blend_readme --check` сверяет опубликованные таблицы с сохранёнными результатами. Команды ниже восстанавливают оценки из подготовленных данных, прогнозов и весов авторов. В столбцах валидации RMSE и MAPE рассчитаны по всем валидационным циклам соответствующей группы.

```bash
python -m benchmarks.peng_cnn_blend --stage validation-metrics --artifacts artifacts --forecasts artifacts/peng_charge_articles_det/curves --output processed_results/peng_cnn_blend
python -m results_analysis_code.peng_author_validation --artifacts artifacts
python -m results_analysis_code.protocol_validation --artifacts artifacts
python -m results_analysis_code.matched_single_validation --artifacts artifacts
python -m results_analysis_code.article_singles --artifacts artifacts
python -m results_analysis_code.b5_profile_validation --artifacts artifacts
python -m results_analysis_code.offline_single_models --archive artifacts/pikan_table71 --refit artifacts/full_20261201_liu_offline_refit_final
python -m results_analysis_code.wang_paper_scoring --artifacts artifacts --source artifacts/article_sources/wang_pinn4soh_full --refit artifacts/full_20261201_liu_offline_refit_final
python -m benchmarks.update_blend_readme
```

Для повтора авторского TabPFN нужны зафиксированные веса и окружение из [инструкции обучения](benchmarks/README.md). Список кандидатов, выбранная одиночная модель и число циклов сохранены [отдельно по протоколам](processed_results/selections/article_singles.csv).

Для разбиений Zhao и архивного Liu скрипт повторно обучает 15 одиночных кандидатов на трёх валидационных фолдах и выбирает модель по общей RMSE всех циклов. В столбце `archive_macro_max_delta` сохранено наибольшее абсолютное расхождение по двум метрикам при повторении прежнего расчёта с равным весом батарей. Максимум составил 0,1672 у Wang 32×2 на XJTU B5. [Метрики повторного прогона](processed_results/selections/matched_single_validation.csv)

### Другие гипотезы

**Online-эксперименты 2 декабря.** В командах ниже `artifacts` — локальный каталог подготовленных наборов, прогнозов по циклам и обученных сетей, описанных в соответствующем протоколе. GitHub хранит компактные планы и результаты. Для собственных повторов укажите новый каталог вывода.

```bash
python -m benchmarks.pgkan_age_residual --artifacts artifacts --output runs/zhao_residual --stage select
python -m benchmarks.pgkan_age_residual --artifacts artifacts --output runs/zhao_residual --stage score
python -m benchmarks.peng_residual_calibration --artifacts artifacts --forecasts artifacts/peng_cnn_blend/curves --output runs/peng_residual
python -m benchmarks.yohannes_kernel --artifacts artifacts --output runs/yohannes_kernel
python -m benchmarks.yohannes_kernel_blend --artifacts artifacts --stage select --kernel-plan runs/yohannes_kernel/plan.json --output runs/yohannes_blend
python -m benchmarks.yohannes_kernel_blend --artifacts artifacts --stage score --output runs/yohannes_blend
python -m benchmarks.yohannes_early_anchor --artifacts artifacts --stage select --output runs/yohannes_trees
python -m benchmarks.yohannes_early_anchor --artifacts artifacts --stage score --output runs/yohannes_trees
```

Для изучения нового ансамбля начните с формулы прогноза в [age_residual.py](soh/age_residual.py), затем посмотрите [списки батарей и фолды](soh/pgkan_protocol.py), [восстановление валидационных прогнозов](soh/matched_validation.py) и [выбор доли компоненты и отдельный расчёт теста](benchmarks/pgkan_age_residual.py). Для Yohannes чтение и проверки идентичности выборок находятся в [online_protocol.py](soh/yohannes/online_protocol.py), модели — в [kernel_health.py](soh/yohannes/kernel_health.py) и [early_charge.py](soh/yohannes/early_charge.py). [Ревью и численные результаты](REPOSITORY_REVIEW.md) · [Какие идеи взяты из статей](benchmarks/SOH_LITERATURE_2024_2026.md#какие-идеи-из-новых-работ-проверили-в-online)

Код экспериментов по статьям находится в пакетах `soh.liu`, `soh.xjtu` и `soh.yohannes`. [Команды запуска в порядке выполнения](experiments/soh/README.md).

Для проверки гипотезы Ridge с поправкой бустинга на пяти группах Peng выполните `python -m benchmarks.peng_ridge_residual --artifacts artifacts --output artifacts/ridge_residual`. Нужны [данные и кэш предыдущих прогонов Peng](processed_results/peng_validation_challenger/README.md). В `weights.json` сохраняется вес поправки с валидации, в `summary.csv` — медианные тестовые ошибки пяти запусков.
На пяти проверенных группах поправка снизила RMSE и MAPE относительно чистого Ridge. На XJTU-3C и TJU-1 она также опередила самостоятельный бустинг. Основной ансамбль ReCharge сохранил преимущество перед Ridge с поправкой во всех пяти группах. [Тестовые метрики](processed_results/peng_ridge_residual/summary.csv) · [Веса поправки](processed_results/peng_ridge_residual/weights.json)
