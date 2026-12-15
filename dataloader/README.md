# Подготовка данных

## XJTU · переобучение трёх компонентов итогового ансамбля

Установите зависимости по [быстрому запуску](../README.md#быстрый-запуск). Из корня клона с Git выполните две команды. Обучение идёт на CPU.

```bash
python -m dataloader.prepare_sources --xjtu-refit artifacts
python -m benchmarks.reproduce --refit-xjtu artifacts
```

Первая команда помещает в `artifacts/article_sources` 55 зарядных CSV Wang по XJTU, исходный класс PINN и модуль `utils.util`, пять файлов Python Peng и три файла Peng с разбиением и результатами. Git фиксирует версии источников. Если раньше были загружены только CSV Wang, команда дополнит выборочную копию исходниками сети. При повторном запуске готовые файлы сверяются с зафиксированной версией. Для восстановления первых минут заряда нужен также отдельный архив с исходными MAT-кривыми. [Данные Wang](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e/data/XJTU%20data) · [Код и результаты Peng](https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b) · [Состав и проверка MAT-архива](../experiments/xjtu_partial_charge/README.md)

Вторая команда заново обучает MLP, CatBoost и RBF для каждого из пяти seed, добавляет сохранённые в репозитории прогнозы TabPFN и Wang PINN4SOH на тех же батареях, применяет зафиксированные веса и записывает метрики по шести режимам в `runs/reproduced_xjtu_refit/xjtu/heldout_comparison.csv`. Для этого эксперимента достаточно базовых зависимостей проекта. [Состав ансамбля и опубликованные результаты](../experiments/xjtu_capacity/README.md#сравнение-на-13-тестовых-батареях)

## Liu · таблица 7.1

Запустите команду из корня после установки проекта.

```bash
python dataloader/prepare_sources.py
python -m soh.liu.pikan_table71
```

Первая команда сохраняет данные и исходники из зафиксированного коммита репозитория Liu et al. в `artifacts/article_sources/`. Вторая строит таблицу соответствия батарей и циклов в `artifacts/pikan_table71/` на CPU. Если в рабочей копии есть архивные прогнозы XJTU B1, команда дополнительно сверяет их с восстановленными строками.

[Разбиение батарей](../processed_results/full_history/folds.json) · [Режимы подготовки признаков](../experiments/soh/README.md).

Для остальных статей используйте [каталог загрузчиков и разбиений](../Notebooks/README.md#от-исходных-данных-до-сравнения). Для Peng файлы батарей читаются из `wang_pinn4soh_full/data`, а состав обучающей и тестовой выборок берётся из результатов `peng_srl_soh`. Для Yohannes загрузчик читает каталоги `DataSet` в авторском репозитории.
