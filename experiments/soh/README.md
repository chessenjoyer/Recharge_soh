# Каталог экспериментов SoH

[Итоговые команды](../../benchmarks/README.md) · [Готовые метрики и отчёты](../../processed_results/README.md) · [Источники данных](../../Data/README.md)

## Скрипты итоговых конфигураций

Здесь собраны инструкции для отдельных исследовательских прогонов. Их реализация лежит в [пакете soh](../../soh/README.md). Чтобы переобучить все итоговые конфигурации и пересчитать метрики, запустите `python -m benchmarks.refit --output artifacts/full_refit`. [Параметры полного прогона](../../benchmarks/README.md#полное-переобучение)

| Протокол | Этап | Основные файлы |
|---|---|---|
| Liu | Авторские веса и сопоставление тестовых циклов | [pikan_table71.py](../../soh/liu/pikan_table71.py) |
| Liu | Модели с полной записью и профильные признаки | [pikan_full_history.py](../../soh/liu/pikan_full_history.py), [pikan_full_history_profiles.py](../../soh/liu/pikan_full_history_profiles.py) |
| Liu | Зафиксированные веса и компактные ансамбли | [pikan_all_blend_subsets.py](../../soh/liu/pikan_all_blend_subsets.py), [pikan_compact_ensembles.py](../../soh/liu/pikan_compact_ensembles.py) |
| Liu | PIKAN с функцией потерь SmoothedMAPE на XJTU B1 | [pikan_xjtu_b1_robust_loss.py](../../soh/liu/pikan_xjtu_b1_robust_loss.py) |
| Yohannes | Авторское разбиение, чтение архива и сверка его результатов | [xjtu_piekan_matched_benchmark.py](../../soh/yohannes/xjtu_piekan_matched_benchmark.py), [xjtu_piekan_article_audit.py](../../soh/yohannes/xjtu_piekan_article_audit.py) |
| Yohannes | Окна, обучение Transformer и компактная смесь | [xjtu_physics_matched.py](../../soh/yohannes/xjtu_physics_matched.py), [xjtu_ncm_compact.py](../../soh/yohannes/xjtu_ncm_compact.py) |
| Yohannes | Итоговый ансамбль по режимам и поправка Ridge для 3C | [xjtu_ncm_regimes.py](../../soh/yohannes/xjtu_ncm_regimes.py) |

## Исследовательские прогоны

| Что исследовалось | Где смотреть |
|---|---|
| Сопоставление PIKAN с базовыми моделями и воспроизводимость Liu | [pikan_reproduction_audit.py](../../soh/liu/pikan_reproduction_audit.py), [pikan_table71_challengers.py](../../soh/liu/pikan_table71_challengers.py), [pikan_table71_blends.py](../../soh/liu/pikan_table71_blends.py), [pikan_table71_filters.py](../../soh/liu/pikan_table71_filters.py), [pikan_mit_confirm.py](../../soh/liu/pikan_mit_confirm.py), [pikan_xjtu_confirm.py](../../soh/liu/pikan_xjtu_confirm.py) |
| Подбор архитектур и ансамблей, проверка валидации | [pikan_causal_blend_search.py](../../soh/liu/pikan_causal_blend_search.py), [pikan_author_honest_blends.py](../../soh/liu/pikan_author_honest_blends.py), [pikan_wide_blends.py](../../soh/liu/pikan_wide_blends.py), [pikan_group_ensembles.py](../../soh/liu/pikan_group_ensembles.py), [pikan_full_history_hybrid.py](../../soh/liu/pikan_full_history_hybrid.py), [pikan_validation_upgrade.py](../../soh/liu/pikan_validation_upgrade.py) |
| XJTU, разбиения по батареям, полные кривые и перенос между режимами | [xjtu_baselines.py](../../soh/xjtu/xjtu_baselines.py), [xjtu_b1_cellwise_upgrade.py](../../soh/xjtu/xjtu_b1_cellwise_upgrade.py), [xjtu_b1_gpu_upgrade.py](../../soh/xjtu/xjtu_b1_gpu_upgrade.py), [xjtu_matched_upgrade.py](../../soh/xjtu/xjtu_matched_upgrade.py), [xjtu_pikan_matched_upgrade.py](../../soh/xjtu/xjtu_pikan_matched_upgrade.py), [pikan_xjtu_b1_charge_curves.py](../../soh/liu/pikan_xjtu_b1_charge_curves.py), [pikan_xjtu_batch_improvement.py](../../soh/liu/pikan_xjtu_batch_improvement.py), [pikan_xjtu_transfer_physics.py](../../soh/liu/pikan_xjtu_transfer_physics.py), [pikan_xjtu_shared_current.py](../../soh/liu/pikan_xjtu_shared_current.py), [xjtu_transformer_pikan_2c.py](../../soh/xjtu/xjtu_transformer_pikan_2c.py) |
| Фильтры и поправки к траекториям | [xjtu_rw_neural_filter.py](../../soh/xjtu/xjtu_rw_neural_filter.py), [xjtu_rw_physics_hybrid.py](../../soh/xjtu/xjtu_rw_physics_hybrid.py), [xjtu_rw_filter_blend_audit.py](../../soh/xjtu/xjtu_rw_filter_blend_audit.py), [pikan_xjtu_shape_smoothing.py](../../soh/liu/pikan_xjtu_shape_smoothing.py), [pikan_cross_dataset_calibration.py](../../soh/liu/pikan_cross_dataset_calibration.py), [pikan_history_guard.py](../../soh/liu/pikan_history_guard.py) |
| Альтернативные модели NCM и отдельный протокол Peng | [xjtu_ncm_full_history.py](../../soh/yohannes/xjtu_ncm_full_history.py), [xjtu_ncm_model_refresh.py](../../soh/yohannes/xjtu_ncm_model_refresh.py), [xjtu_peng2026_benchmark.py](../../soh/xjtu/xjtu_peng2026_benchmark.py) |
| Отчёт предыдущего этапа Liu | [pikan_final_benchmark_report.py](../../soh/liu/pikan_final_benchmark_report.py) формирует исследовательскую сводку. Актуальные результаты находятся в [финальном прогоне](../../processed_results/final_replay/liu.csv). |

Некоторые исследовательские файлы содержат функции, которые вызываются в итоговом прогоне. Используйте таблицы выше, чтобы выбирать точку входа по задаче.

## Подготовка среды

Запускайте команды из корня репозитория под Python 3.11 или новее. Скрипты обучения PIKAN и нейросетей для B1 требуют PyTorch с CUDA. Для CPU-проверки кода и просмотра сохранённых результатов GPU не требуется.

```bash
python -m pip install -e ".[test,plots]"
python -m pytest
python -c "import torch; print(torch.cuda.is_available())"
```

Подготовьте архивный код авторов и таблицу их экспериментов. Выходы сохраняются в `artifacts/pikan_table71/`.

```bash
python dataloader/prepare_sources.py
python -m soh.liu.pikan_table71
```

## Базовые прогнозы и ансамбли

В таблице скрипты расположены в порядке зависимостей. Запускайте каждую стадию отдельной командой, например `python -m soh.liu.pikan_causal_blend_search --stage select`. Стадии `seal` и `freeze` фиксируют выбор на батареях разработки до оценки на тесте.

| Скрипт | Порядок стадий |
|---|---|
| [`pikan_causal_blend_search.py`](../../soh/liu/pikan_causal_blend_search.py) | `select`, `freeze`, `evaluate` |
| [`xjtu_rw_filter_blend_audit.py`](../../soh/xjtu/xjtu_rw_filter_blend_audit.py) | `freeze`, `test`. Для общего эксперимента на обеих стадиях укажите `--groups XJTU_B1 XJTU_B2 XJTU_B3 XJTU_B4 XJTU_B5 XJTU_B6 TJU_B1 TJU_B2 TJU_B3 MIT HUST`. |
| [`pikan_all_blend_subsets.py`](../../soh/liu/pikan_all_blend_subsets.py) | `lock`, `seal`, `test` |
| [`pikan_wide_blends.py`](../../soh/liu/pikan_wide_blends.py) | `select`, `seal`, `test`. Для сводки этого этапа добавьте `report`. |
| [`pikan_author_honest_blends.py`](../../soh/liu/pikan_author_honest_blends.py) | `select`, `tune` для групп ниже, `seal`, `test`. Для сводки добавьте `report`. |
| [`pikan_group_ensembles.py`](../../soh/liu/pikan_group_ensembles.py) | `train`, `select`, `test`. Для сводки добавьте `report`. |
| [`pikan_validation_upgrade.py`](../../soh/liu/pikan_validation_upgrade.py) | `train`, `diagnostic` для B1, B5 и B6, `select`, `test`, `report`. |

Настройка оригинальной архитектуры и диагностическое сравнение повторяют опубликованные наборы групп:

```bash
python -m soh.liu.pikan_author_honest_blends --stage tune --tracks causal --groups XJTU_B1 XJTU_B2 XJTU_B5 TJU_B3 HUST
python -m soh.liu.pikan_author_honest_blends --stage tune --tracks offline --groups XJTU_B1 XJTU_B3 XJTU_B4 XJTU_B6 TJU_B3 HUST
python -m soh.liu.pikan_validation_upgrade --stage diagnostic --groups XJTU_B1 XJTU_B5 XJTU_B6
```

## Эксперименты XJTU и итоговый отчёт

1. [`pikan_xjtu_batch_improvement.py`](../../soh/liu/pikan_xjtu_batch_improvement.py): стадии `train`, `tabular`, `change`, `select`, `test`, `report`.
2. [`pikan_xjtu_transfer_physics.py`](../../soh/liu/pikan_xjtu_transfer_physics.py): стадии `pooled`, `templates`, `opt`, `select`, `test`, `ablation`, `cv_phase`, `cv_phase_test`.
3. Выполните проверки сглаживания и переносимого PIKAN. Для последних двух экспериментов B1 сравниваются разные инициализации и отдельный вариант подбора по MAPE.

```bash
python -m soh.liu.pikan_xjtu_shape_smoothing
python -m soh.liu.pikan_xjtu_shape_smoothing --calibrate
python -m soh.liu.pikan_xjtu_shape_smoothing --profile-calibration
python -m soh.liu.pikan_xjtu_shared_current
python -m soh.liu.pikan_xjtu_shape_smoothing --seed-ensemble
python -m soh.liu.pikan_xjtu_shape_smoothing --mape-choice
python -m soh.liu.pikan_xjtu_b1_robust_loss --stage train
python -m soh.liu.pikan_xjtu_b1_robust_loss --stage test
python -m soh.liu.pikan_xjtu_transfer_physics --stage report
```

Для модели B1 на сырых кривых заряда скачайте [`Battery Dataset.zip`](https://zenodo.org/records/10963339). В архиве используются `Batch-1/2C_battery-*.mat`. Укажите локальный путь к архиву в стадиях подготовки и аудита.

```bash
python -m soh.liu.pikan_xjtu_b1_charge_curves --stage prepare --archive "Battery Dataset.zip"
python -m soh.liu.pikan_xjtu_b1_charge_curves --stage audit --archive "Battery Dataset.zip"
python -m soh.liu.pikan_xjtu_b1_charge_curves --stage train
python -m soh.liu.pikan_xjtu_b1_charge_curves --stage test
python -m soh.liu.pikan_cross_dataset_calibration
python -m soh.liu.pikan_final_benchmark_report
```

Чтобы посмотреть опубликованные метрики авторов, запустите `python -m benchmarks.summary --table article`. [`plot_benchmark.py`](../../results_analysis_code/plot_benchmark.py) строит графики по опубликованным таблицам. График отдельного исследования по четырём наборам входит в выходы `pikan_final_benchmark_report.py`.

## Эксперименты с полной историей

После подготовки исходников и запуска `pikan_table71.py` можно обучить модели по полному записанному профилю каждой батареи. Веса выбираются по трём фолдам разработки, собранным по батареям. Тестовые батареи совпадают с таблицей 7.1.

```bash
python -m soh.liu.pikan_full_history_profiles
python -m soh.liu.pikan_full_history --stage all
```

Профильные модели обучаются на CPU. Полный набор по умолчанию использует CUDA. Компактный прогон на CPU имеет фиксированный бюджет.

Для моделей используется seed 42, для перестановки пар PIKAN — 420. Фильтры используют seed 642 для строк и 842 для пар. В файлах selection.json сохраняются батареи каждого фолда и настройки прогона. При воспроизведении используйте те же версии пакетов и тот же тип вычислительного устройства.

```bash
python -m soh.liu.pikan_full_history --stage all --device cpu --pikan-epochs 12 --neural-epochs 12 --filter-epochs 12 --filter-batches 2 --pair-limit 384 --tree-iterations 140 --output artifacts/pikan_table71/full_history_compact
```

Если готов компактный прогон и профильный эксперимент по одной группе, можно сравнить их ансамбль с отдельным PIKAN.

```bash
python -m soh.liu.pikan_full_history_hybrid --groups HUST
```

Для XJTU B2 и TJU B1 поставлена отдельная проверка сглаживания полной траектории. Она читает сохранённые прогнозы предыдущих ансамблей и профильного эксперимента. Выбор внутри каждого набора вариантов выполняется по валидации.

```bash
python -m soh.liu.pikan_history_guard
```

## IAW-PI-EKAN на XJTU/NCM

Для проверки архивных прогнозов и переобучения нужны зафиксированные исходники Yohannes. Полный набор архитектур дополнительно использует Wang PINN4SOH, KAN из подготовленного снимка Liu и зависимость `psutil`.

```bash
python -m pip install -e ".[ncm]"
python dataloader/prepare_sources.py
git clone https://github.com/zackjohan/IAW-PI-EKAN-for-SOH.git artifacts/article_sources/yohannes_pi_ekan
git -C artifacts/article_sources/yohannes_pi_ekan checkout --detach 40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa
git clone https://github.com/wang-fujin/PINN4SOH.git artifacts/article_sources/wang_pinn4soh_full
git -C artifacts/article_sources/wang_pinn4soh_full checkout --detach cc3cc5053caf38f04e0665f7f88cb109144d035e
python -m soh.yohannes.xjtu_piekan_article_audit
python -m soh.yohannes.xjtu_physics_matched --device cuda --runs 10
python -m soh.yohannes.xjtu_ncm_model_refresh --with-transformers
python -m soh.yohannes.xjtu_ncm_full_history --device cpu --runs 10 --epochs 40
python -m soh.yohannes.xjtu_ncm_full_history --smooth-base-checkpoints artifacts/xjtu_physics_matched
python -m soh.yohannes.xjtu_ncm_compact
python -m soh.yohannes.xjtu_ncm_regimes
```

Скрипт `xjtu_ncm_full_history.py` обучает модели с полным профилем и сохраняет checkpoints, прогнозы и метрики в `artifacts/xjtu_ncm_full_history/`. Скрипты обучения перед ним воспроизводят эксперименты с ограниченным окном и профильным блендингом. Для быстрой проверки первого используйте `xjtu_physics_matched.py --smoke --device cpu --runs 1`. [Разбиение и результаты](../../processed_results/pi_ekan/README.md)

Для компактной сводки `xjtu_ncm_compact.py` использует сохранённые checkpoints `xjtu_physics_matched.py` и `xjtu_ncm_full_history.py`. Состав фиксируется до расчёта тестовых метрик. Для четырёх сокращённых конфигураций Liu запустите `python -m soh.liu.pikan_compact_ensembles` после подготовки OOF и тестовых прогнозов этапов `full_history_profiles`, `xjtu_batch_improvement`, `xjtu_transfer_physics` и `validation_upgrade`. Выходы появятся в `artifacts/xjtu_ncm_compact/` и `artifacts/pikan_table71/compact_five/`.

Скрипт `xjtu_ncm_regimes.py` обучает табличные кандидаты и поправку 3C, затем сохраняет тестовые прогнозы, таблицы по режимам и батареям и выбранные параметры в `artifacts/xjtu_ncm_regimes/`. Таблица по батареям сохраняется в `per_cell.csv`. По умолчанию используется опубликованный состав компактной смеси. После повторного обучения передайте `--compact artifacts/xjtu_ncm_compact/selection.json`, чтобы использовать новый состав.

## Дополнительный протокол Peng на XJTU

Скрипт использует опубликованные реализации Peng и обработанные признаки XJTU из Wang PINN4SOH. Сначала подготовьте копию Wang по инструкции выше.

```bash
git clone https://github.com/13927/srl-battery-soh.git artifacts/article_sources/peng_srl_soh
git -C artifacts/article_sources/peng_srl_soh checkout --detach 27306249f439c68c06bdd0f6a8f9fb23cda8aa7b
python -m soh.xjtu.xjtu_peng2026_benchmark
python -m soh.xjtu.xjtu_matched_upgrade
```
