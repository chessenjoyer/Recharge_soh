# Указатель Python-файлов

Для запуска начните с [гайда](GUIDE.md). Здесь можно найти назначение конкретного файла или названия его основных функций.

## Команды воспроизведения

| Файл | Назначение |
|---|---|
| [benchmarks/reproduce.py](benchmarks/reproduce.py) | Восстанавливает таблицы по сохранённым прогнозам и сверяет их с опубликованными значениями. |
| [soh/release/xjtu_readme.py](soh/release/xjtu_readme.py) | Сверяет медианы по пяти seed и строит таблицы для шести режимов XJTU. |
| [results_analysis_code/xjtu_report.py](results_analysis_code/xjtu_report.py) | Формирует приложение Word с результатами по 13 тестовым батареям. |
| [results_analysis_code/xjtu_diagnostics_report.py](results_analysis_code/xjtu_diagnostics_report.py) | Собирает таблицы и рисунки для трёх новых разделов отчёта по XJTU. |

## Три отдельных эксперимента XJTU

| Эксперимент | Где обучаются модели | Где проверяется результат |
|---|---|---|
| Физические ограничения Wang | [Четыре варианта функции потерь](experiments/xjtu_wang_loss_ablation/run.py) и [контроль при одинаковом числе эпох](experiments/xjtu_wang_loss_ablation/fixed_epochs.py) | [Парные сравнения по батареям и контрольные суммы прогнозов](experiments/xjtu_wang_loss_ablation/score.py) |
| Перенос между режимами | [Внешнее и внутреннее разбиения](experiments/xjtu_unseen_regime/run.py), [модели](experiments/xjtu_unseen_regime/models.py) и [парная проверка CatBoost](experiments/xjtu_unseen_regime/matched_control.py) | [Аудит батарей, признаков, весов и метрик](experiments/xjtu_unseen_regime/audit.py) |
| Ранняя зарядка | [Извлечение окон из MAT](experiments/xjtu_partial_charge/extract.py), [сопоставление с Wang и Peng](experiments/xjtu_partial_charge/prepare.py), [обучение и оценка](experiments/xjtu_partial_charge/score.py) | [Проверка влияния будущих отсчётов](experiments/xjtu_partial_charge/check_prefix.py) и [сравнение двух способов чтения MAT](experiments/xjtu_partial_charge/check_reader.py) |

## Текущие эксперименты Peng online

| Файл | Назначение |
|---|---|
| [benchmarks/peng_online_selection.py](benchmarks/peng_online_selection.py) | Выбирает семейство отдельно для каждой группы по двум валидационным метрикам и оценивает зафиксированный план. |
| [experiments/xjtu_capacity/refit_selected.py](experiments/xjtu_capacity/refit_selected.py) | Переобучает выбранные компоненты общего ансамбля XJTU для пяти seed. |
| [experiments/xjtu_capacity/heldout.py](experiments/xjtu_capacity/heldout.py) | Применяет зафиксированные веса к прогнозам на 13 тестовых батареях и сравнивает два общих ансамбля по шести режимам. |
| [benchmarks/peng_conditional_blend.py](benchmarks/peng_conditional_blend.py) | Проверяет зависимость веса одного прогноза от оценки SoH в текущем цикле. |
| [benchmarks/peng_innovation_filter.py](benchmarks/peng_innovation_filter.py) | Проверяет фильтр локального тренда с учётом разногласия моделей. |
| [benchmarks/peng_health_marker.py](benchmarks/peng_health_marker.py) | Запускает поиск переносимого монотонного индикатора среди зарядных признаков. |
| [benchmarks/peng_increment_observer.py](benchmarks/peng_increment_observer.py) | Проверяет регрессию изменений SoH с подвижной точкой отсчёта. |
| [benchmarks/peng_charge_partition.py](benchmarks/peng_charge_partition.py) | Проверяет признаки фаз постоянного тока и постоянного напряжения. |
| [benchmarks/peng_robust_boost.py](benchmarks/peng_robust_boost.py) | Запускает бустинг по сплайнам, внутрибатарейные приращения и аугментацию mixup. |
| [soh/peng/cell_mixup.py](soh/peng/cell_mixup.py) | Подбирает пары обучающих батарей с близким SoH для аугментации. |
| [soh/peng/conditional_blend.py](soh/peng/conditional_blend.py) | Считает зависящие от состояния веса по текущим прогнозам компонент. |
| [soh/peng/charge_partition.py](soh/peng/charge_partition.py) | Строит признаки CC и CV по зарядным измерениям. |
| [soh/peng/health_marker.py](soh/peng/health_marker.py) | Определяет знак и форму монотонной зависимости SoH внутри обучающих фолдов. |
| [soh/peng/increment_observer.py](soh/peng/increment_observer.py) | Оценивает изменение SoH между двумя наблюдаемыми зарядами. |
| [soh/peng/innovation_filter.py](soh/peng/innovation_filter.py) | Вычисляет и проверяет поправку к прогнозу по двум последним блокам. |
| [soh/peng/observer_evaluation.py](soh/peng/observer_evaluation.py) | Сравнивает зафиксированные наблюдатели по батареям и запускам. |
| [soh/peng/robust_boost.py](soh/peng/robust_boost.py) | Обучает аддитивный бустинг по зарядным признакам со штрафом за смещение по ячейкам. |
| [soh/peng/within_cell.py](soh/peng/within_cell.py) | Обучает модели изменений внутри батареи и линейной экстраполяции. |
| [soh/peng/candidate_benchmark.py](soh/peng/candidate_benchmark.py) | Готовит валидационные и тестовые выборки для сравнения зарядных индикаторов. |
| [results_analysis_code/plot_peng_selection.py](results_analysis_code/plot_peng_selection.py) | Строит график изменений RMSE и MAPE по группам Peng. |

## Model/recharge_baseline

| Файл | Назначение |
|---|---|
| [__init__.py](Model/recharge_baseline/__init__.py) | ReCharge research baseline. Scores are not calibrated failure probabilities. |
| [pikan_catboost.py](Model/recharge_baseline/pikan_catboost.py) | Compare PIKAN_opt and CatBoost on the same held-out XJTU batteries. |
| [pikan_sources.py](Model/recharge_baseline/pikan_sources.py) | Download the PIKAN source files at the pinned revision and record their SHA-256 hashes. |
| [soh_metrics.py](Model/recharge_baseline/soh_metrics.py) | Evaluate saved SoH predictions without training or changing the test split. |
| [soh_prototype.py](Model/recharge_baseline/soh_prototype.py) | Compare Ridge, MLP and a monotone-rate PINN on eight XJTU cells. |

## benchmarks

| Файл | Назначение |
|---|---|
| [peng_residual_calibration.py](benchmarks/peng_residual_calibration.py) | Проверяет перенос поправки SoH между батареями Peng. |
| [pgkan_age_residual.py](benchmarks/pgkan_age_residual.py) | Выбирает долю сплайна с бустингом по валидации и применяет план на тестовых батареях Zhao. |
| [yohannes_kernel.py](benchmarks/yohannes_kernel.py) | Сравнивает регрессию по зарядным признакам с вариантом с трендом на восьми наборах. |
| [yohannes_kernel_blend.py](benchmarks/yohannes_kernel_blend.py) | Проверяет, дополняет ли зафиксированная ядровая модель исходный ансамбль. |
| [yohannes_early_anchor.py](benchmarks/yohannes_early_anchor.py) | Сравнивает лес с привязкой к первым наблюдениям батареи и такой же лес без привязки. |
| [__init__.py](benchmarks/__init__.py) | Published ReCharge SoH benchmarks. |
| [check_release.py](benchmarks/check_release.py) | Command interface for :mod:`soh.release.check_release`. |
| [compare_articles.py](benchmarks/compare_articles.py) | Rescore the Liu and Peng predictions on the same XJTU battery-cycle pairs. |
| [compare_modes.py](benchmarks/compare_modes.py) | Compare input availability with the model and held-out batteries fixed. |
| [compare_online_authors.py](benchmarks/compare_online_authors.py) | Compare refitted author networks and the cell-bagged online ensemble on shared test cycles. |
| [compare_peng_online.py](benchmarks/compare_peng_online.py) | Match three online runs cycle by cycle and compare them to Peng Table 10. |
| [full_run.py](benchmarks/full_run.py) | Run SoH experiments using local copies of the authors' repositories. |
| [peng_capacity_plateau.py](benchmarks/peng_capacity_plateau.py) | Double matched parameter budgets until source-cell validation plateaus, then refit. |
| [peng_causal.py](benchmarks/peng_causal.py) | Train history-aware regressors on Peng Table 10's strict-online cells and contexts. |
| [peng_cell_stack.py](benchmarks/peng_cell_stack.py) | Fit stacking weights on source OOF forecasts, then evaluate locked weights on Peng's test. |
| [peng_followup_neural_blends.py](benchmarks/peng_followup_neural_blends.py) | Rebalance the six similarity follow-ups using the new battery-held-out predictions. |
| [peng_candidates.py](benchmarks/peng_candidates.py) | Парное сравнение пяти кандидатов и подбор веса на валидационных батареях Peng. |
| [peng_candidate_report.py](benchmarks/peng_candidate_report.py) | Фиксация выбора по OOF и сводка тестовых ошибок. |
| [peng_online_ablation.py](benchmarks/peng_online_ablation.py) | Validation-only blend refinement and fixed 2 x 2 component ablation for Peng. |
| [peng_online_challenge.py](benchmarks/peng_online_challenge.py) | Train-only scaled regressors and causal filters on six prespecified Peng cohorts. |
| [peng_refinement.py](benchmarks/peng_refinement.py) | Промежуточный эксперимент с физическими моделями Peng. Три фолда по батареям, пять тестовых запусков и сравнение абляций. |
| [peng_damage_filter.py](benchmarks/peng_damage_filter.py) | Проверка физического фильтра на прогнозах выбранных моделей, повтор базовых метрик и расчёт итоговой таблицы. |
| [peng_causal_stack.py](benchmarks/peng_causal_stack.py) | Предыдущий ансамбль и фильтр Холта для сравнения. |
| [peng_liu_models.py](benchmarks/peng_liu_models.py) | Обучение восьми сетей Liu и подбор весов на разбиениях Peng. |
| [peng_liu_report.py](benchmarks/peng_liu_report.py) | Сравнение бюджетов обучения Liu и проверка выбранных эпох. |
| [peng_online_neural_blends.py](benchmarks/peng_online_neural_blends.py) | Refit online sequence models and old + new blends on each published Peng split. |
| [peng_original_ml.py](benchmarks/peng_original_ml.py) | Run Peng's original strict-online Ridge and GBDT evaluator on its published cells. |
| [peng_pipeline.py](benchmarks/peng_pipeline.py) | Fit the ReCharge blend on the strict-online splits and contexts of Peng Table 10. |
| [peng_ridge_residual.py](benchmarks/peng_ridge_residual.py) | Test an additive boosting correction to Ridge on five strict-online Peng groups. |
| [peng_sequence_capacity.py](benchmarks/peng_sequence_capacity.py) | Source-battery validation of wider KANs and sequence encoders on XJTU-2C. |
| [peng_charge_articles.py](benchmarks/peng_charge_articles.py) | Сравнивает CNN–Transformer с CBAM и без него, GRU со штрафом направления и без него на батареях Peng. |
| [peng_cnn_blend.py](benchmarks/peng_cnn_blend.py) | Запуск эксперимента на 11 группах Peng. `select_all` фиксирует веса по валидации, `score_all` читает сохранённый план и оценивает тест. |
| [peng_cnn_stability.py](benchmarks/peng_cnn_stability.py) | Сравнивает подбор весов на 3C и satellite. Этап `select` фиксирует планы по валидации, `score` рассчитывает ошибки на тестовых батареях. |
| [peng_initial_charge.py](benchmarks/peng_initial_charge.py) | Оценивает SoH после первых 0,1 А·ч на исходных кривых XJTU-2C и сравнивает два варианта внимания. |
| [peng_tabm.py](benchmarks/peng_tabm.py) | Evaluate the official TabM on Peng's fixed battery splits with source-only selection. |
| [peng_tabpfn_views.py](benchmarks/peng_tabpfn_views.py) | Evaluate a fixed, equal-weight blend of the three Peng TabPFN inputs. |
| [peng_tuned.py](benchmarks/peng_tuned.py) | Retrain and tune strict-online models on Peng's eleven Table 10 splits. |
| [peng_validation_challenger.py](benchmarks/peng_validation_challenger.py) | Select on battery-held-out predictions, lock all five groups, then score the public test. |
| [pgkan_neural_blends.py](benchmarks/pgkan_neural_blends.py) | Fit causal windows and reselect the ensemble on each of Zhao's four battery splits. |
| [pgkan_online.py](benchmarks/pgkan_online.py) | Fit and compare one online ensemble on each PGKAN split, including pooled TJU. |
| [plot_full_run.py](benchmarks/plot_full_run.py) | Render the matched online and retrospective SoH comparisons. |
| [plot_supervisor.py](benchmarks/plot_supervisor.py) | Plot the strict-online comparison shown in the supervisor's Word report. |
| [refit.py](benchmarks/refit.py) | Train the released ReCharge models and calculate RMSE and MAPE. |
| [replay.py](benchmarks/replay.py) | Command interface for :mod:`soh.release.replay`. |
| [report_author_refits.py](benchmarks/report_author_refits.py) | Compare fresh author networks to ReCharge using explicit cell/cycle keys. |
| [report_matched_modes.py](benchmarks/report_matched_modes.py) | Publish the complete paired Liu-split ablation and rescore it on Liu checkpoint keys. |
| [report_online_neural_blends.py](benchmarks/report_online_neural_blends.py) | Collect completed online refits, verify old metrics and match author rows before release. |
| [report_peng_tuned.py](benchmarks/report_peng_tuned.py) | Verify strict-online forecasts and export compact comparisons with Peng and the previous run. |
| [search.py](benchmarks/search.py) | Launch battery-disjoint SoH architecture search. |
| [stages.py](benchmarks/stages.py) | Порядок команд, входы и выходы полного обучения по пяти статьям. |
| [summary.py](benchmarks/summary.py) | Command interface for :mod:`soh.release.summary`. |
| [train_author_soh.py](benchmarks/train_author_soh.py) | Refit the published PINN4SOH, PIKAN or PGKAN with the authors' data loader. |
| [update_blend_readme.py](benchmarks/update_blend_readme.py) | Render or verify the SoH comparisons in the README from the released result tables. |
| [verify_controls.py](benchmarks/verify_controls.py) | Quantify drift after retraining the released controls on identical keys. |
| [wang_archive.py](benchmarks/wang_archive.py) | Compare all 110 regular PINN4SOH archive predictions on measured SoH and identified cells. |
| [xjtu_2c_gap.py](benchmarks/xjtu_2c_gap.py) | Paired cycle replay and validation-selected online calibration on XJTU-2C. |
| [yohannes_online_neural_blends.py](benchmarks/yohannes_online_neural_blends.py) | Capacity search on Yohannes' validation cells, before and after the current charge. |

## dataloader

| Файл | Назначение |
|---|---|
| [prepare_sources.py](dataloader/prepare_sources.py) | Основные определения: `main` |

## results_analysis_code

| Файл | Назначение |
|---|---|
| [peng_plot.py](results_analysis_code/peng_plot.py) | Сравнение ошибок выбранных моделей ReCharge и повтора Peng по каждой группе. |
| [peng_cnn_cell_errors.py](results_analysis_code/peng_cnn_cell_errors.py) | Считает ошибки по батареям и третям истории, отключает CNN для сравнения и строит график. |
| [peng_cnn_weight_sensitivity.py](results_analysis_code/peng_cnn_weight_sensitivity.py) | Повторяет подбор весов с исключением целых батарей или целых фолдов. |
| [article_singles.py](results_analysis_code/article_singles.py) | Восстанавливает метрики одиночных моделей для таблиц сравнения с публикациями. |
| [published_table.py](results_analysis_code/published_table.py) | Показывает ошибки в точности первоисточника и считает выигрыш только на сопоставимых тестах. |
| [paper_selection.py](results_analysis_code/paper_selection.py) | Как авторы пяти статей выбирали модель и эпоху для каждого набора. Общий источник пояснений для README и отчёта. |
| [wang_paper_scoring.py](results_analysis_code/wang_paper_scoring.py) | Повторяет авторский расчёт ошибок из таблицы 2 Wang на архивных прогнозах и прогнозах ReCharge. |
| [b5_profile_validation.py](results_analysis_code/b5_profile_validation.py) | Повторяет калибровку offline-ансамбля XJTU B5 внутри обучающих фолдов и сохраняет прогноз каждого валидационного цикла. |
| [peng_single_pool.py](results_analysis_code/peng_single_pool.py) | Собирает прогнозы одиночных кандидатов Peng на общих валидационных циклах и восстанавливает тестовый прогноз выбранной модели. |
| [matched_single_validation.py](results_analysis_code/matched_single_validation.py) | Воспроизводит прогнозы по валидационным батареям для 15 одиночных кандидатов на разбиениях Zhao и архивного Liu. |
| [offline_single_models.py](results_analysis_code/offline_single_models.py) | Выбирает одиночную модель по валидации offline и рассчитывает её ошибки по правилам тестов Liu и Wang. |
| [protocol_validation.py](results_analysis_code/protocol_validation.py) | Восстанавливает валидационные ошибки фиксированных ансамблей для сравнений с Liu, Zhao и Yohannes. |
| [peng_author_validation.py](results_analysis_code/peng_author_validation.py) | Оценивает зафиксированные конфигурации таблицы 10 Peng на валидационных циклах ReCharge. |
| [peng_physics_plot.py](results_analysis_code/peng_physics_plot.py) | График сравнения физических моделей, смесей и предыдущего результата Peng. |
| [article_tables.py](results_analysis_code/article_tables.py) | Paired author and ReCharge metrics for the published README and Word report. |
| [published_table.py](results_analysis_code/published_table.py) | Отображает опубликованные метрики с исходной точностью и считает победы только для сопоставимых групп. |
| [check_release.py](results_analysis_code/check_release.py) | Compatibility entry point for `python -m benchmarks.check_release`. |
| [plot_benchmark.py](results_analysis_code/plot_benchmark.py) | Command interface for :mod:`soh.release.plot_benchmark`. |
| [refresh_notebook.py](results_analysis_code/refresh_notebook.py) | Command interface for :mod:`soh.release.refresh_notebook`. |
| [summarize.py](results_analysis_code/summarize.py) | Compatibility entry point for `python -m benchmarks.summary`. |
| [supervisor_report.py](results_analysis_code/supervisor_report.py) | Generate the supervisor report from the released comparison tables. |
| [word_tables.py](results_analysis_code/word_tables.py) | Shared Word table, heading and citation formatting. |

## soh

| Файл | Назначение |
|---|---|
| [age_residual.py](soh/age_residual.py) | Сплайн возрастного тренда и бустинг по остаткам, полученным на отложенных тренировочных батареях. |
| [pgkan_protocol.py](soh/pgkan_protocol.py) | Читает авторское разбиение Zhao и списки батарей по фолдам. |
| [matched_validation.py](soh/matched_validation.py) | Восстанавливает валидационные прогнозы фиксированного ансамбля по исходным батареям. |
| [__init__.py](soh/__init__.py) | ReCharge state-of-health library. |
| [architecture_search.py](soh/architecture_search.py) | Select architectures on development batteries and refit fixed choices. |
| [blend_selection.py](soh/blend_selection.py) | Ensemble weights from out-of-fold predictions. |
| [causal_capacity.py](soh/causal_capacity.py) | Cycle-level SoH regressors using only the observed charge history of each cell. |
| [cell_similarity.py](soh/cell_similarity.py) | Online ridge regression and residual transfer conditioned on early charge measurements. |
| [constants.py](soh/constants.py) | Paths, data protocols, seeds and experiment settings for ReCharge SoH. |
| [cycle_data.py](soh/cycle_data.py) | Battery splits and features for the historical and causal SoH protocols. |
| [metrics.py](soh/metrics.py) | RMSE и MAPE по каждой батарее и в среднем по группе. |
| [sequence_models.py](soh/sequence_models.py) | Окна по батареям, обучение LSTM, GRU, Transformer и KAN, выбор ширины по валидации. |
| [soh_models.py](soh/soh_models.py) | Comparable per-cycle regressors with paired physics ablations. |
| [trend_constraint.py](soh/trend_constraint.py) | Two-branch charge-history network with matched growth-penalty controls. |

## soh/liu

| Файл | Назначение |
|---|---|
| [__init__.py](soh/liu/__init__.py) | Liu PIKAN protocol. |
| [pikan_all_blend_subsets.py](soh/liu/pikan_all_blend_subsets.py) | Evaluate all non-empty model subsets with 1% weights and cell-disjoint selection. |
| [pikan_author_honest_blends.py](soh/liu/pikan_author_honest_blends.py) | Cross-fitted author PIKAN-medium blends for causal and offline SoH estimation. |
| [pikan_causal_blend_search.py](soh/liu/pikan_causal_blend_search.py) | Choose causal per-cycle SoH blends in integer percent steps on held-out training cells. |
| [pikan_compact_ensembles.py](soh/liu/pikan_compact_ensembles.py) | Refit weights for the four oversized Liu ensembles, using OOF predictions. |
| [pikan_cross_dataset_calibration.py](soh/liu/pikan_cross_dataset_calibration.py) | Calibrate frozen SOH ensembles using only battery-disjoint development predictions. |
| [pikan_final_benchmark_report.py](soh/liu/pikan_final_benchmark_report.py) | Build the 11-cohort PIKAN benchmark report from frozen experiment artifacts. |
| [pikan_full_history.py](soh/liu/pikan_full_history.py) | Refit the Table 7.1 model families with complete sensor profiles. |
| [pikan_full_history_hybrid.py](soh/liu/pikan_full_history_hybrid.py) | Blend the full-profile ensemble with a separately refitted PIKAN. |
| [pikan_full_history_profiles.py](soh/liu/pikan_full_history_profiles.py) | Validate full-profile regression and curve neighbors on the Table 7.1 split. |
| [pikan_group_ensembles.py](soh/liu/pikan_group_ensembles.py) | Retrain PIKAN Opt on the article's development batteries and blend by cohort. |
| [pikan_history_guard.py](soh/liu/pikan_history_guard.py) | Screen full-history corrections around the strong published ReCharge anchors. |
| [pikan_mit_confirm.py](soh/liu/pikan_mit_confirm.py) | Evaluate ten independent fits on the PIKAN MIT split. |
| [pikan_reproduction_audit.py](soh/liu/pikan_reproduction_audit.py) | Separate released PIKAN weights, preprocessing, and locally retrained models. |
| [pikan_table71.py](soh/liu/pikan_table71.py) | Audit all PIKAN Table 7.1 cohorts and test a fixed causal SoH smoother. |
| [pikan_table71_blends.py](soh/liu/pikan_table71_blends.py) | Cell-disjoint stacking and fixed mixtures with the released PIKAN checkpoint. |
| [pikan_table71_challengers.py](soh/liu/pikan_table71_challengers.py) | Train joint-RMSE/MAPE challengers on the eleven published PIKAN cell splits. |
| [pikan_table71_filters.py](soh/liu/pikan_table71_filters.py) | Choose a causal PIKAN filter by both errors on XJTU B1 validation cells. |
| [pikan_validation_upgrade.py](soh/liu/pikan_validation_upgrade.py) | Compare extrapolating PIKAN features and two validation protocols. |
| [pikan_wide_blends.py](soh/liu/pikan_wide_blends.py) | Select five- to ten-model causal SoH ensembles from ten candidates. |
| [pikan_xjtu_b1_charge_curves.py](soh/liu/pikan_xjtu_b1_charge_curves.py) | Align original 2C charges to PIKAN rows and estimate SoH from charge only. |
| [pikan_xjtu_b1_robust_loss.py](soh/liu/pikan_xjtu_b1_robust_loss.py) | Fit robust supervised losses within the author PIKAN architecture on XJTU B1. |
| [pikan_xjtu_batch_improvement.py](soh/liu/pikan_xjtu_batch_improvement.py) | Compare SoH ensembles on six XJTU batches, holding out whole cells for validation. |
| [pikan_xjtu_confirm.py](soh/liu/pikan_xjtu_confirm.py) | Repeat the Table 7.1 comparisons for each of the six XJTU batches. |
| [pikan_xjtu_shape_smoothing.py](soh/liu/pikan_xjtu_shape_smoothing.py) | Validate a smooth degradation prior on the XJTU battery-disjoint folds. |
| [pikan_xjtu_shared_current.py](soh/liu/pikan_xjtu_shared_current.py) | Train one PIKAN Opt on XJTU batteries with comparable CC current. |
| [pikan_xjtu_transfer_physics.py](soh/liu/pikan_xjtu_transfer_physics.py) | Run XJTU transfer training, validation, replay, and reporting. |
| [transfer_models.py](soh/liu/transfer_models.py) | XJTU cohorts, Opt training and transfer regressors shared by the Liu experiments. |
| [transfer_report.py](soh/liu/transfer_report.py) | Summarize frozen XJTU transfer experiments and render the article comparisons. |

## soh/peng

| Файл | Назначение |
|---|---|
| [cnn_forecasts.py](soh/peng/cnn_forecasts.py) | Сопоставляет прогнозы CNN с ячейками и циклами валидации или теста. |
| [cnn_selection.py](soh/peng/cnn_selection.py) | Выбирает состав ансамбля с CNN по ошибкам на валидационных батареях. |
| [residual_calibration.py](soh/peng/residual_calibration.py) | Оценивает систематическое смещение прогноза по другим батареям и проверяет долю поправки. |
| [__init__.py](soh/peng/__init__.py) | Пакет протокола Peng. |
| [challengers.py](soh/peng/challengers.py) | Regressors for the battery-held-out Peng follow-up experiments. |
| [charge_attention.py](soh/peng/charge_attention.py) | CNN–Transformer и модуль CBAM из эксперимента по мотивам CCT-Net. |
| [charge_blend.py](soh/peng/charge_blend.py) | Выбор весов и состава ансамбля до пяти моделей на валидационных прогнозах. |
| [stable_charge_blend.py](soh/peng/stable_charge_blend.py) | Проверяет, даёт ли изменение доли CNN устойчивое снижение ошибок на исключённых валидационных батареях. |
| [charge_reference.py](soh/peng/charge_reference.py) | Восстанавливает действующий ансамбль и возвращает прогнозы его отдельных моделей. Здесь же применяется общая причинная фильтрация для старого и нового бенчмарков. |
| [charge_consistency.py](soh/peng/charge_consistency.py) | GRU и штраф за ошибку направления изменения SoH из статьи о SC-PINN, формула 18. |
| [initial_charge.py](soh/peng/initial_charge.py) | Читает исходные MAT-записи XJTU, выделяет первые 0,1 А·ч и переводит сигналы на равномерную сетку по заряду. |
| [data.py](soh/peng/data.py) | Cell splits and online features for Peng et al., Table 10. |
| [exposure.py](soh/peng/exposure.py) | Восемь режимов заряда, накопленная экспозиция, ограничение на скорости деградации и две физические абляции. |
| [neural_exposure.py](soh/peng/neural_exposure.py) | Сеть DamageNet, внутренний выбор эпохи по батареям и переобучение на полном контексте. |
| [physical_gp.py](soh/peng/physical_gp.py) | Гауссовский процесс с моделью накопленной деградации в качестве среднего прогноза. |
| [damage_filter.py](soh/peng/damage_filter.py) | Рекурсия двух состояний для оценки длительного снижения ёмкости и обратимых изменений. |
| [additive_gp.py](soh/peng/additive_gp.py) | Регрессия с отдельными ядрами для зарядных признаков и изменения относительно начала истории. |
| [pohlmann_gp.py](soh/peng/pohlmann_gp.py) | Регрессия по главным компонентам с составным ядром. |
| [bias.py](soh/peng/bias.py) | Поправка по траекториям обучающих батарей. |
| [ensemble.py](soh/peng/ensemble.py) | Фильтр Холта, число компонентов и выбор доли новой модели. |
| [transfer.py](soh/peng/transfer.py) | PLS и локальная регрессия по похожим циклам обучающих батарей. |
| [protocol.py](soh/peng/protocol.py) | Фиксация настроек и решений до теста. |
| [liu_models.py](soh/peng/liu_models.py) | Перенос авторских сетей Liu в online-протокол Peng. |
| [trajectory.py](soh/peng/trajectory.py) | Ridge и радиальная поправка по истории зарядов. |
| [evaluation.py](soh/peng/evaluation.py) | Score fixed predictions per battery and aggregate Peng's five refits. |
| [history.py](soh/peng/history.py) | Alignment and causal filtering of ordered Peng cell trajectories. |
| [run_data.py](soh/peng/run_data.py) | Read aligned cached forecasts and battery-level folds for the two Peng follow-ups. |
| [selection.py](soh/peng/selection.py) | Model selection on Peng's training cells. |
| [tuned_models.py](soh/peng/tuned_models.py) | Candidate grid for the battery-disjoint strict-online Peng experiment. |

## soh/release

| Файл | Назначение |
|---|---|
| [__init__.py](soh/release/__init__.py) | Published scores and benchmark orchestration. |
| [check_release.py](soh/release/check_release.py) | Check committed benchmark artifacts without model weights or raw data. |
| [evaluation.py](soh/release/evaluation.py) | Shared source checks and metric alignment for the release commands. |
| [plot_benchmark.py](soh/release/plot_benchmark.py) | Build benchmark tables and figures from saved results. |
| [plot_style.py](soh/release/plot_style.py) | Common SciencePlots settings for ReCharge figures with Russian labels. |
| [refit.py](soh/release/refit.py) | Train every model in the release and score the pinned article test splits. |
| [refit_liu.py](soh/release/refit_liu.py) | Rebuild the models behind the eleven released Liu rows from battery CSVs. |
| [refresh_notebook.py](soh/release/refresh_notebook.py) | Refresh the published Liu summary in the standalone notebook and run it. |
| [replay.py](soh/release/replay.py) | Replay the published Liu and Yohannes comparisons from pinned local artifacts. |
| [summary.py](soh/release/summary.py) | Основные определения: `read_csv`, `read_final`, `read_wide_observed` |

## soh/xjtu

| Файл | Назначение |
|---|---|
| [__init__.py](soh/xjtu/__init__.py) | XJTU experiments and model components. |
| [xjtu_b1_cellwise_upgrade.py](soh/xjtu/xjtu_b1_cellwise_upgrade.py) | Tune XJTU B1 SoH models on whole held-out training cells. |
| [xjtu_b1_gpu_upgrade.py](soh/xjtu/xjtu_b1_gpu_upgrade.py) | Compare trend-constrained neural regressors on the XJTU B1 cell split. |
| [xjtu_baselines.py](soh/xjtu/xjtu_baselines.py) | Evaluate cycle-life regressors on the original BatteryLife XJTU split. |
| [xjtu_matched_upgrade.py](soh/xjtu/xjtu_matched_upgrade.py) | Source-only tuning of additional methods under the published Peng XJTU split. |
| [xjtu_peng2026_benchmark.py](soh/xjtu/xjtu_peng2026_benchmark.py) | Re-run Peng et al. (2026) Table 10 on XJTU and compare source-only tuning. |
| [xjtu_pikan_matched_upgrade.py](soh/xjtu/xjtu_pikan_matched_upgrade.py) | Compare additional models on the exact archived XJTU PIKAN 2C tensors. |
| [xjtu_rw_filter_blend_audit.py](soh/xjtu/xjtu_rw_filter_blend_audit.py) | Cross-fit the physical CatBoost filter and audit members of the Table 7.1 blends. |
| [xjtu_rw_neural_filter.py](soh/xjtu/xjtu_rw_neural_filter.py) | Causal neural fusion of CatBoost and a nonnegative capacity-loss rate. |
| [xjtu_rw_physics_hybrid.py](soh/xjtu/xjtu_rw_physics_hybrid.py) | Evaluate a degradation-constrained neural estimator and a CatBoost hybrid. |
| [xjtu_transformer_pikan_2c.py](soh/xjtu/xjtu_transformer_pikan_2c.py) | Evaluate the ReCharge Transformer on the archived PIKAN XJTU-2C split. |

## soh/yohannes

| Файл | Назначение |
|---|---|
| [online_protocol.py](soh/yohannes/online_protocol.py) | Проверяет состав частей выборки, идентичность наблюдений и метрики базовой модели. |
| [kernel_health.py](soh/yohannes/kernel_health.py) | Оценивает SoH по радиальным базисам зарядных признаков с необязательным убывающим трендом. |
| [kernel_blend.py](soh/yohannes/kernel_blend.py) | Выбирает по валидации долю ядровой модели в смеси из максимум пяти компонент. |
| [early_charge.py](soh/yohannes/early_charge.py) | Строит признаки относительно первых доступных зарядов и обучает ExtraTrees. |
| [__init__.py](soh/yohannes/__init__.py) | Yohannes IAW-PI-EKAN protocol. |
| [all_chemistries.py](soh/yohannes/all_chemistries.py) | Train compact models and select blends on the original Yohannes validation batteries. |
| [chemistry_data.py](soh/yohannes/chemistry_data.py) | Reconstruct the eight published splits and aligned cycle-level prediction tasks. |
| [chemistry_models.py](soh/yohannes/chemistry_models.py) | Small, validation-tuned models for inference from per-cycle charge summaries. |
| [chemistry_summary.py](soh/yohannes/chemistry_summary.py) | Consolidate independent runs and compare only explicitly aligned observations. |
| [hnei_window_audit.py](soh/yohannes/hnei_window_audit.py) | Identify the HNEI input window from archived targets and predictions, then refit on it. |
| [refit_blend.py](soh/yohannes/refit_blend.py) | Compare the fixed ReCharge ensemble with and without a retrained PI-EKAN. |
| [refit_chemistry_checkpoints.py](soh/yohannes/refit_chemistry_checkpoints.py) | Train the pinned upstream PI-EKAN architecture, objective and optimizers from scratch. |
| [verify_chemistry_checkpoints.py](soh/yohannes/verify_chemistry_checkpoints.py) | Replay the upstream solution network on each current test set and audit the archive. |
| [xjtu_ncm_compact.py](soh/yohannes/xjtu_ncm_compact.py) | Fix a five-checkpoint budget for ReCharge on the published NCM split. |
| [xjtu_ncm_full_history.py](soh/yohannes/xjtu_ncm_full_history.py) | Benchmark ReCharge models with the full recorded charge history on XJTU/NCM. |
| [xjtu_ncm_model_refresh.py](soh/yohannes/xjtu_ncm_model_refresh.py) | Fit the Table 7.1 model families on the IAW-PI-EKAN NCM split. |
| [xjtu_ncm_regimes.py](soh/yohannes/xjtu_ncm_regimes.py) | Train full-record models and evaluate a shared NCM portfolio by charge regime. |
| [xjtu_physics_matched.py](soh/yohannes/xjtu_physics_matched.py) | Train PINN and Transformer variants on the exact XJTU PI-EKAN protocol. |
| [xjtu_piekan_article_audit.py](soh/yohannes/xjtu_piekan_article_audit.py) | Reconcile published PI-EKAN numbers with XJTU prediction archives. |
| [xjtu_piekan_matched_benchmark.py](soh/yohannes/xjtu_piekan_matched_benchmark.py) | Compare point estimators using the original PI-EKAN XJTU CSVs and splits. |

## tests

| Файл | Назначение |
|---|---|
| [test_age_residual.py](tests/test_age_residual.py) | Проверяет причинность прогноза и число моделей в составе. |
| [test_run_stage_selection.py](tests/test_run_stage_selection.py) | Проверяет возобновление экспериментов с несколькими устройствами автора. |
| [test_peng_cnn_blend_workflow.py](tests/test_peng_cnn_blend_workflow.py) | Проверяет выбор и порядок этапов CNN. |
| [test_peng_residual_calibration.py](tests/test_peng_residual_calibration.py) | Проверяет калибровку остатков и раздельный отбор по батареям. |
| [test_yohannes_scores.py](tests/test_yohannes_scores.py) | Проверяет векторные и столбцовые прогнозы SoH. |
| [test_yohannes_kernel_blend.py](tests/test_yohannes_kernel_blend.py) | Проверяет исходный ансамбль при нулевом весе и лимит числа моделей. |
| [test_yohannes_early_anchor.py](tests/test_yohannes_early_anchor.py) | Проверяет причинность индивидуальной точки отсчёта и выбор без тестовых файлов. |
| [test_author_refit_alignment.py](tests/test_author_refit_alignment.py) | Проверки: `test_tju_cell_identity_includes_chemistry_folder`, `test_author_comparison_requires_matching_cells_cycles_and_labels` |
| [test_causal_capacity.py](tests/test_causal_capacity.py) | Проверки: `test_charge_views_are_prefix_invariant_and_reset_between_batteries`, `test_rbf_physics_penalty_discourages_growth_on_observed_training_pairs` |
| [test_cell_stack.py](tests/test_cell_stack.py) | Проверки: `test_equal_battery_weight_and_sparse_nonnegative_solution`, `test_invalid_oof_input_fails_closed`, `test_paired_interval_preserves_equal_group_weight_and_all_seeds` |
| [test_kan_source.py](tests/test_kan_source.py) | Проверки: `test_pinned_kan_accepts_plain_checkout_and_validates_legacy_manifest` |
| [test_online_neural_windows.py](tests/test_online_neural_windows.py) | Проверки: `test_window_uses_only_same_cell_prefix`, `test_sequence_parameter_budget_matches_trainable_weights` |
| [test_peng_ablation.py](tests/test_peng_ablation.py) | Проверки: `test_removing_pls_preserves_the_other_components_relative_weights`, `test_every_candidate_blend_counts_tabm_as_two_heads` |
| [test_peng_online_challenge.py](tests/test_peng_online_challenge.py) | Проверки: `test_history_and_filter_are_causal_and_restart_at_cell_boundary`, `test_model_budget_counts_tabm_heads_and_alignment_rejects_extra_keys`, `test_similarity_uses_only_available_prefix_and_is_independent_of_query_order` |
| [test_peng_exposure.py](tests/test_peng_exposure.py) | Накопление повреждения, равновесная поправка и причинность признаков. |
| [test_peng_neural_exposure.py](tests/test_peng_neural_exposure.py) | Неубывающее нейросетевое повреждение, разбиение для ранней остановки и независимость прогноза от будущих измерений. |
| [test_peng_pipeline.py](tests/test_peng_pipeline.py) | Проверки: `test_heldout_mask_is_independent_of_capacity`, `test_score_per_battery_then_take_median_across_refits` |
| [test_peng_tabm_alignment.py](tests/test_peng_tabm_alignment.py) | Проверки: `test_tabm_join_rejects_misaligned_forecasts` |
| [test_peng_tabpfn_views.py](tests/test_peng_tabpfn_views.py) | Проверки: `test_fixed_shape_and_detection_of_query_dependencies` |
| [test_pikan_comparison.py](tests/test_pikan_comparison.py) | Проверки: `test_pairs_do_not_cross_battery_or_cycle_gap`, `test_duplicate_cycle_is_rejected`, `test_catboost_weights_match_pair_endpoint_objective` |
| [test_pikan_validation_upgrade.py](tests/test_pikan_validation_upgrade.py) | Проверки: `test_soft_age_stays_ordered_beyond_training_and_is_prefix_invariant`, `test_blocked_validation_purges_adjacent_pair_endpoints`, `test_guard_uses_paired_validation_battery_errors` |
| [test_refit_coverage.py](tests/test_refit_coverage.py) | Проверки: `test_refit_verification_requires_every_planned_group` |
| [test_release_structure.py](tests/test_release_structure.py) | Проверки: `test_library_imports_do_not_depend_on_commands`, `test_full_refit_matches_the_released_recipes` |
| [test_soh_architecture_search.py](tests/test_soh_architecture_search.py) | Проверки: `sensor_rows`, `test_online_prefix_and_offline_age_have_different_availability`, `test_search_freezes_both_protocols_before_opening_held_out_targets` |
| [test_soh_metrics.py](tests/test_soh_metrics.py) | Проверки: `test_soh_metric_units`, `test_zero_target_rejected` |
| [test_yohannes_chemistry_timing.py](tests/test_yohannes_chemistry_timing.py) | Проверки: `test_forecast_uses_only_preceding_complete_charges` |
