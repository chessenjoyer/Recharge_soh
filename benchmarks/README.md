# Итоговые бенчмарки SoH

Все команды запускаются из корня ReCharge. [Ноутбуки по статьям](../Notebooks/README.md) показывают разбиения и результаты. [stages.py](stages.py) перечисляет входы и выходы этапов, [full_run.py](full_run.py) отвечает за запуск.

Для пересчёта итоговых таблиц из клона достаточно `python -m benchmarks.reproduce` в установленном окружении. [Установка и команды переобучения](../README.md#быстрый-запуск)

## Итоговый прогон Peng

Для раздельного обучения по 11 группам используйте сохранённые в репозитории результаты кандидатов. Первая команда фиксирует выбор по валидации, вторая читает этот план и оценивает его на тестовых батареях.

```powershell
python -m benchmarks.peng_online_selection --stage select --output runs/peng_selection
python -m benchmarks.peng_online_selection --stage score --output runs/peng_selection
```

Файл `runs/peng_selection/comparison.csv` можно сверить с [опубликованной таблицей](../processed_results/peng_online_selection/comparison.csv). Отдельно проверено общее обучение на шести режимах XJTU. [Результаты на тех же 13 тестовых батареях и команды пересчёта](../experiments/xjtu_capacity/README.md)

## Физические модели и фильтр Peng

Для воспроизведения этого промежуточного эксперимента нужны каталоги `article_sources/peng_srl_soh`, `article_sources/wang_pinn4soh_full`, `soh_peng_full_20261201`, `soh_peng_tabm_20261201` и `soh_peng_neural_blends_dec01` внутри `artifacts`. Скрипт читает состав исходных ансамблей из [сохранённых весов](../processed_results/peng_causal_stack/weights.json).

```powershell
python -m benchmarks.peng_refinement --physics --artifacts artifacts --output artifacts/peng_physics_replay
python -m benchmarks.peng_damage_filter --artifacts artifacts --anchors artifacts/peng_physics_replay --output artifacts/peng_filter_replay
```

- `--artifacts` задаёт каталог исходных данных и базовых прогнозов. `--output` задаёт отдельный каталог для результатов. Опубликованная копия находится в [peng_physics_final](../processed_results/peng_physics_final/README.md).
- `--physics` добавляет три регрессора: модель накопленной деградации, её нейросетевое расширение и гауссовский процесс с физическим средним. Проверяются самостоятельные прогнозы, смеси, наблюдатель и две абляции исходной модели. Для сравнения предыдущего набора кандидатов опустите этот флаг и укажите другой каталог вывода. [Предыдущие результаты](../processed_results/peng_online_refinement/README.md)
- На каждую группу приходится три валидационных фолда по батареям. В каждом контексте Peng доступно до 2 048 обучающих циклов. У нейросети лимит 200 эпох и ранняя остановка после 20 эпох без улучшения внутренней RMSE. Лучшую эпоху используют для переобучения на полном обучающем контексте. Внешние валидационные батареи служат для выбора модели и её доли в ансамбле.
- `plans.json` хранит веса, параметры обработки и итоговый выбор по каждой группе. `validation_cells.csv` содержит диагностику смещения по валидационным батареям. `by_seed.csv` содержит ошибки всех вариантов на пяти тестовых запусках (seed 0–4), `comparison.csv` — медианы по группам. `neural_epochs.csv` содержит 88 записей подбора эпох для сети.

Вторая команда применяет к прогнозам первого шага фильтр износа и восстановления, выбирая его отдельно по группе на валидации. Файл `by_group.csv` содержит парные метрики исходного и итогового прогнозов. [Таблица и уравнения фильтра](../processed_results/peng_damage_filter/README.md)

Если три набора базовых прогнозов уже созданы командой `full_run` в папках `peng/`, `tabm/` и `peng_neural/`, используйте единый запуск ниже. Результаты окажутся в `artifacts/full_run/published/peng_physics_final/` и `artifacts/full_run/published/peng_damage_filter/`.

```powershell
python -m benchmarks.full_run --workspace . --output artifacts/full_run --steps peng_physics peng_damage_filter
```

## Online-сети и пересчёт ансамблей

Для переноса восьми авторских моделей Liu на все 11 групп Peng используйте [peng_liu_models.py](peng_liu_models.py). [Условия обучения, веса и метрики рядом с текущим ансамблем и Peng](../processed_results/peng_liu_online/README.md)

Полный прогон использует до 200 эпох, разогрев 30 эпох и остановку после 20 эпох без улучшения средней по батареям RMSE. Для каждой модели, группы, фолда и seed эпоха выбирается на внутренних батареях. Затем модель переобучается на полном контексте до этой эпохи. Внешние валидационные прогнозы используются для выбора весов смеси. Команды сохраняют результаты отдельно от прогона на 16 эпох.

```powershell
python -m benchmarks.peng_liu_models --artifacts artifacts --output artifacts/liu_peng_online_200epochs_es20 --device cuda
python -m benchmarks.peng_liu_report --run artifacts/liu_peng_online_200epochs_es20 --short processed_results/peng_liu_online --output processed_results/peng_liu_online_early_stopping
```

После обучения сетей можно воспроизвести подбор весов, причинную фильтрацию и сравнение с регрессией по истории зарядки. Укажите новый каталог для каждого прогона. [Таблица по 11 группам и интерпретация](../processed_results/peng_causal_stack/README.md)

```powershell
python -m benchmarks.peng_causal_stack --artifacts artifacts --output artifacts/peng_causal_stack
python -m benchmarks.peng_causal_stack --artifacts artifacts --output artifacts/peng_trajectory_stack --trajectory
```

Полный прогон включает шесть дополнительных этапов. На каждом разбиении подбираются размеры LSTM, GRU, Transformer, KAN и PI-KAN. Состав ансамбля фиксируется до расчёта тестовых метрик. [Результаты по протоколам и группам](../processed_results/online_neural_blends/README.md)

| Этап | Что пересчитывает |
|---|---|
| `peng_neural` | 11 групп Peng, три фолда по батареям и пять тестовых контекстов. Сравнивает прежние и новые компоненты вместе. |
| `peng_followup_neural` | Отдельно обновляет опыт с подбором по сходству на шести группах с прежними настройками сглаживания среди кандидатов. |
| `pgkan_neural` | Обучает модели на разбиениях Zhao и сверяет прогнозы по идентификатору батареи и циклу. |
| `matched_neural` | Пересчитывает online-ветку опыта с нормировкой на 11 разбиениях Liu и сравнивает ошибки с сохранённым авторским чекпойнтом. |
| `yohannes_neural` | Обучает модели на восьми наборах для двух моментов оценки SoH, до и после текущего заряда. |
| `neural_comparison` | Пересчитывает сопоставление с Liu и Wang на общих строках, собирает таблицы, составы и график. |

Если базовые этапы уже записаны в `artifacts/full_run`, пересчёт можно выполнить одним вызовом. Параметр `--list` печатает индивидуальные команды и пути к исходным файлам.

```bash
python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda --steps peng_neural peng_followup_neural pgkan_neural matched_neural yohannes_neural neural_comparison
```

## Полный прогон по авторам

Установите зависимости для графиков, отчёта и моделей командой `python -m pip install -e ".[plots,report,tabpfn,tabm,ncm,linear-tree]"`. Подготовьте авторские репозитории и локальные веса TabPFN. Список путей для вашей машины можно получить до запуска обучения.

```bash
python -m benchmarks.full_run --workspace . --output artifacts/full_run --list
python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda
```

Первым идёт строгий online Peng. Для каждой группы сравниваются 24 конфигурации на трёх фолдах по батареям. Затем выполняются пять обучений финалистов и оценка двух способов смешивания. Предобученные веса TabPFN фиксированы, его локальное обучение задаёт размеченный контекст. У Wang, KAN, табличных регрессоров и бустинга параметры оцениваются заново. [Сетка и протокол](PENG_TUNED.md)

Дополнительный эксперимент `tabm_oof → tabm_fit → tabm_freeze → tabm_test → tabm_report` проверяет две конфигурации TabM. Используются те же исключённые батареи, пять обучающих контекстов и одинаковые тестовые циклы. Две внутренние головы TabM учитываются в ограничении на размер ансамбля. [Данные, обучение и состав смесей](../processed_results/peng_tabm/README.md)

В `matched` десять конфигураций оцениваются на одинаковых циклах Liu в трёх режимах. Подбор выполняется отдельно при каждой нормировке. В `yohannes` используются восемь разбиений по химиям. Команды `liu`, `wang` и `pgkan` обучают авторские сети. Путь к отдельной копии PGKAN передаётся через `--pgkan-source`. Каждый шаг пишет свой журнал. Опция `--steps peng stack` запускает только указанные этапы. Для повтора обучения выберите новый каталог вывода.

Для продолжения прерванного подбора Peng укажите прежний каталог и `--steps peng --resume-peng`. Завершённые группы и коэффициенты проверяются перед повторным использованием. Шаги построения графиков и отчёта можно повторять отдельно через `--steps plots author_plots supervisor`.

| Публикуемый результат | Что хранится локально |
|---|---|
| Итоговые RMSE и MAPE, ошибки по seed, составы ансамблей, перечень фолдов | Прогнозы каждого цикла, обучающие контексты, подробные журналы и веса нейросетей |
| Сжатый CSV исторических запусков и соответствие циклов B1 | Исходные архивы батарей и авторские чекпойнты |

Сохранённые прогнозы для подбора весов содержат только батареи разработки. Новый способ смешивания подбирает неотрицательные веса по средним квадратам ошибок отдельных батарей, по очереди исключает одну батарею из подбора и усредняет веса. Сначала оставляет до пяти компонентов, затем повторяет расчёт на этом составе. [Реализация подбора](../soh/blend_selection.py) · [Проверка на общем тесте](peng_cell_stack.py)

Для батареи $b$ с $n_b$ циклами строим матрицу ошибок моделей $E_b$ и вычисляем $C_b=E_b^{\mathsf T}E_b/n_b$. При исключении одной из $B$ батарей берём среднюю матрицу $C$ остальных. Ищем минимум $w^{\mathsf T}Cw/s+\|w\|_2^2/(B-1)$ при $w_j\ge 0$ и $\sum_j w_j=1$, где $s$ — минимальный диагональный элемент $C$ с нижней границей $10^{-12}$. Первый член оценивает ошибку смеси, второй снижает чувствительность весов к одной батарее. Финальная RMSE по-прежнему рассчитывается по протоколу статьи.

| Задача | Команда | Что читает и выдаёт |
|---|---|---|
| Подобрать архитектуру | `python -m benchmarks.search --mode both --output artifacts/architecture_search` | Сравнивает модели на батареях разработки, переобучает победителей и оценивает отдельно онлайн и офлайн. [Протокол и аудит](ARCHITECTURE_SEARCH.md) |
| Сравнить ансамбли | `python -m benchmarks.search --mode all --blend --features history --epochs 18 --seeds 42 --output artifacts/matched` | Подбирает модели и веса на валидационных батареях. Оценивает три режима на одинаковых тестовых циклах. [Настройки прогона](ARCHITECTURE_SEARCH.md#запуск) |
| Сравнить online и offline | `python -m benchmarks.compare_modes --output artifacts/mode_ablation` | Фиксирует HistGB, сравнивает четыре комбинации признаков на одних тестовых циклах. [Итоги](COMPARISONS.md) |
| Сопоставить Liu и Peng | `python -m benchmarks.compare_articles --liu artifacts/final_replay/liu_test_predictions.csv --peng artifacts/peng_matched_xjtu --output artifacts/liu_peng_common_rows` | Пересчитывает ошибки по совпавшим батареям и циклам. [Условия](COMPARISONS.md#liu-pikan-и-peng-tabpfn-на-общих-циклах-xjtu) |
| Переобучить ансамбль по протоколу Peng | `python -m benchmarks.peng_pipeline --output artifacts/peng_pipeline_online` | Выбирает состав смеси по обучающим батареям Peng, переобучает её на пяти контекстах и сравнивает RMSE с таблицей 10. [Данные и параметры](ARCHITECTURE_SEARCH.md#пайплайн-recharge-в-строгом-online-peng) |
| Переобучить итоговые модели | `python benchmarks/refit.py --output artifacts/full_refit --verify-refit` | Обучает модели ReCharge по обоим протоколам и сохраняет прогнозы, RMSE и MAPE. |
| Посмотреть таблицу сравнения | `python -m benchmarks.summary --table final` | Выводит сравнение ReCharge с таблицей 7.1 Liu по 11 группам. |
| Проверить результаты в репозитории | `python -m benchmarks.check_release` | Сверяет таблицы, разбиения, составы ансамблей и данные ноутбука. |
| Повторить итоговую оценку | `python -m benchmarks.replay --output artifacts/final_replay` | Проверяет зафиксированные авторские источники, повторно считает ошибки и пишет прогнозы и таблицы в новый каталог. |

Команды `summary` и `check_release` используют стандартную библиотеку Python и данные из Git. [Метрики Liu](../processed_results/full_refit/liu.csv) · [Метрики Yohannes](../processed_results/full_refit/yohannes.csv)

### Входы для запуска с чистой копии

В таблице путь к внешнему источнику указан относительно `<workspace>/artifacts/article_sources/`. Оставьте у авторских репозиториев каталог `.git` и переключите каждый на версию, указанную в ссылке. Загрузчик проверяет ревизии, а для данных PGKAN также сверяет содержимое CSV по идентификаторам Git.

| Локальный каталог или файл | Что в нём читает полный прогон | Откуда получить |
|---|---|---|
| `peng_srl_soh/` | Код эксперимента, состав групп и опубликованные результаты Peng в `results/battery/bexp56_strict_rerun*` и `bexp60_strict_tabpfn_cpu*`. По ним восстанавливаются тестовые батареи, порядок строк, seed и ориентиры таблицы 10. | [Peng, строгий online-протокол](https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b) |
| `wang_pinn4soh_full/` | Подготовленные CSV в `data/` для XJTU, TJU, HUST и MIT служат входом Peng и Wang. Архивы `results/Ours/*.zip` содержат прогнозы, метки и журналы десяти авторских экспериментов на группу. | [Wang, PINN4SOH](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e) |
| `upstream_pikan/` | Таблицы циклов `Data/`, исходники, 11 чекпойнтов `pretrained_models/PIKAN/model_*.pth` и авторские таблицы результатов для сверки с §7.1. Те же CSV используются в проверке PGKAN. | `python dataloader/prepare_sources.py` подготовит [копию Liu, PIKAN](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee). |
| `pikan/manifest.json` и файлы рядом с ним | Этап `refit` загружает авторский `PIKAN_opt` из снимка и проверяет хеши его исходников. Для нового поиска `peng` и `matched` также подходит исходная копия Liu. | Тот же [скрипт подготовки](../dataloader/prepare_sources.py) извлекает файлы из закреплённого коммита Liu. |
| `yohannes_pi_ekan/` | CSV восьми химических групп в `DataSet/*/PS-BO Window Selected/`, остальные доступные окна HNEI и авторские `model.pth`, `true_label.npy`, `pred_label.npy` в `Results/SOH_estimation/IAW_PI_EKAN_SOH/`. | [Yohannes, IAW‑PI‑EKAN](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa) |
| `pgkan/` или каталог из `--pgkan-source` | Код PGKAN и Git-дерево исходных файлов данных. Прогон сверяет CSV с копией Liu перед обучением. | [PGKAN, версия для сравнения](https://github.com/USTC-AI4EEE/PGKAN/tree/ab77ef14edc4b0c4cafa65771b834950a4292fb4) |
| `tabpfn_v3/tabpfn-v3-regressor-v3_default.ckpt` | Предобученные веса TabPFN для этапов `peng` и `three_views`. SHA-256 `311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301`. | [Prior Labs, TabPFN v3](https://huggingface.co/Prior-Labs/tabpfn_3) |

При `--workspace .` запускайте подготовку Liu из корня ReCharge. Если данные лежат отдельно, перейдите в каталог, указанный в `--workspace`, и запустите установленным интерпретатором скрипт ReCharge по абсолютному пути. Скрипт создаёт обе папки Liu относительно текущего каталога.

Фиксированные рецепты ансамблей, разбиения по батареям и контрольные цифры поставляются в самом ReCharge. Для `refit` сохраните каталоги `processed_results/{final_replay,full_history,history_guard,pi_ekan}`. Шаг `controls` использует `architecture_search/` и `full_refit/` внутри `processed_results`. При `--author-device release` устройство для каждой оригинальной сети берётся из `processed_results/author_refit/metrics.csv`. [Рецепты моделей](../processed_results/final_replay/refit_protocol.json) · [Разбиения Liu](../processed_results/full_history/folds.json)

Peng заново выбирает до 2048 циклов из обучающих батарей на каждый seed и сохраняет контрольные суммы контекстов в `<output>/peng/<группа>/contexts.json`. TabM обучается с нуля. При отдельном запуске смешивания, сверки или графиков указывайте тот же `--output`, в котором уже отработали предыдущие этапы.

Для фиксированного XJTU B1 (`PIKAN + SmoothedMAPE`) используются таблицы циклов Liu. Архив первичных кривых `Battery Dataset.zip` нужен для отдельного эксперимента по зарядным кривым. Если в рабочем каталоге сохранились `artifacts/pikan_reference/author_loader_tensors.npz` или `artifacts/xjtu_b1_pikan_smoothing/predictions.csv`, код дополнительно сверит тензоры или номера циклов B1. [Обучение B1](../soh/release/refit_liu.py) · [Проверки тензоров и циклов](../soh/liu/pikan_table71.py)

## Полное переобучение

```bash
python -m pip install -e .
python dataloader/prepare_sources.py
git clone https://github.com/zackjohan/IAW-PI-EKAN-for-SOH.git artifacts/article_sources/yohannes_pi_ekan
git -C artifacts/article_sources/yohannes_pi_ekan checkout --detach 40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa
python benchmarks/refit.py --output artifacts/full_refit --verify-refit
```

Скрипт переобучает конфигурации ReCharge для всех 11 групп Liu, в том числе PIKAN, физические модели и стеки с обучаемой поправкой. Для Yohannes он заново обучает три Transformer, табличные модели и Ridge для 3C. Код использует зафиксированные рецепты Liu, включая веса ансамблей. Подбор для NCM выполняется по валидационным батареям. Для сравнения с авторами скрипт использует веса Liu и архив прогнозов Yohannes.

Результаты пишутся в новый каталог. `liu.csv` содержит метрики ансамблей и сравнение с Liu. `liu_members.csv` содержит метрики их базовых моделей. В `yohannes_recharge/` лежит оценка моделей, ансамблей и каждой батареи, а в `yohannes_members.csv` — параметры прогонов трёх Transformer.

CUDA используется по умолчанию. `--verify-refit` сравнивает RMSE и MAPE с контрольным GPU-прогоном с допуском `1e-6`. Для запуска на CPU используйте `--device cpu`. Для одного протокола передайте `--benchmark liu` или `--benchmark yohannes`, для отдельных групп Liu — `--liu-groups XJTU_B1 TJU_B2`. `--workspace` задаёт папку, в которой находится `artifacts/`.

[Скрипт запуска](refit.py) · [Код переобучения](../soh/release/refit.py) · [Рецепты Liu](../processed_results/final_replay/refit_protocol.json) · [Метрики полного прогона](../processed_results/full_refit/README.md)

## Как повторить итоговый прогон

```bash
python -m pip install -e .
python -m benchmarks.replay --output artifacts/final_replay --refit-liu --refit-yohannes
```

Добавьте `--benchmark liu` или `--benchmark yohannes`, чтобы прогнать один протокол. Каталог вывода должен быть новым. `--workspace` указывает корень рабочей папки с `artifacts/`, если данные находятся вне копии ReCharge.

| Протокол | Какие артефакты нужны | Что делает повторная оценка |
|---|---|---|
| Liu PIKAN | Checkout `artifacts/article_sources/upstream_pikan`, снимок кода `artifacts/article_sources/pikan` и банки прогнозов из `artifacts/pikan_table71/`. Оба источника готовит `dataloader/prepare_sources.py`. Компактный банк по умолчанию лежит в `artifacts/pikan_table71/compact_five/`. Другой путь передаётся через `--liu-compact-dir`. | Повторяет инференс 11 авторских чекпойнтов и считает ошибки опубликованных конфигураций ReCharge. `--refit-liu` переобучает пять классических конфигураций XJTU B3, TJU B2, TJU B3, MIT и HUST. Для остальных шести используются сохранённые прогнозы. |
| Yohannes IAW-PI-EKAN | Зафиксированный checkout `artifacts/article_sources/yohannes_pi_ekan`, файл `artifacts/xjtu_physics_matched/protocol.json` и три файла `checkpoints/Transformer_{43,44,52}.pth` в той же папке. | Пересчитывает авторский архив и переобучает табличную часть, включая Ridge для 3C. `--refit-yohannes` повторяет обучение трёх Transformer на устройстве из протокола. Для опубликованных прогонов это CUDA. |

Инструкции подготовки источников, обучения и получения банков приведены в [каталоге экспериментов](../experiments/soh/README.md). Результаты готовых прогонов и версии авторских источников перечислены в [описании проверки воспроизводимости](../REPOSITORY_REVIEW.md).

## Где читать код

| Файл | Роль |
|---|---|
| [replay.py](../soh/release/replay.py) | Запускает протоколы Liu и Yohannes, сверяет тестовые строки и записывает результаты. |
| [summary.py](../soh/release/summary.py) | Собирает сравнение из опубликованных CSV. Из него же формируются таблицы README и ноутбука. |
| [check_release.py](../soh/release/check_release.py) | Проверяет согласованность артефактов релиза. |
| [pikan_full_history_profiles.py](../soh/liu/pikan_full_history_profiles.py) | Профильные признаки, Ridge со сплайнами, KNN и другие модели итоговых конфигураций Liu. |
| [xjtu_ncm_regimes.py](../soh/yohannes/xjtu_ncm_regimes.py) | Состав ансамбля Yohannes по режимам и поправка Ridge для 3C. |

Для повторной оценки используйте `python -m benchmarks.replay`.


## Peng · дополнительные модели для online-оценки

На признаках текущего и предыдущих циклов строятся шесть компонент PLS. В этих координатах LightGBM обучает небольшие деревья с линейной регрессией в листьях. PLS, масштабирование и деревья учатся только на обучающих батареях каждого фолда. Прогноз сравнивается с ансамблем на тех же строках и пяти seed.

Вес нового прогноза меняется от 0 до 1 с шагом 0,01. Если в ансамбле уже пять голов, освобождается место компонента с наименьшим весом. TabM считается за две головы. Сглаживание фиксируется по исходному рецепту. Замена допускается при снижении **обеих** валидационных ошибок. Из подходящих вариантов выбирается минимум среднего двух ошибок, делённых на соответствующие ошибки исходного ансамбля. На тесте сохраняются три результата — исходный ансамбль, новый отдельный регрессор и выбранная смесь.

После этапа `peng_neural` эксперимент запускается как `peng_pls_linear_tree`. Отдельный вызов с ранее обученными прогнозами:

```shell
python -m benchmarks.peng_candidates --artifacts artifacts --run-dir artifacts/full_run --output artifacts/linear_tree_check
```

Для продолжения полного пайплайна с первого незавершённого этапа укажите `--start-at ИМЯ_ЭТАПА` и прежний каталог вывода. Для частично завершённого подбора Peng добавьте `--resume-peng`. Завершённые результаты этапа должны присутствовать для всех его последующих зависимостей.

В том же эксперименте доступны `--model pls_matern`, `svr_raw`, `svr_first` и `svr_median5`. Для трёх SVR одинаковы разбиения, целевая переменная, контексты и параметры. Меняется только набор признаков. Команда `python -m benchmarks.peng_candidate_report freeze ПАПКА` выбирает один вариант на группу по валидационным ошибкам. Команда `report` читает зафиксированный выбор и рассчитывает итоговую таблицу по пяти тестовым seed.
