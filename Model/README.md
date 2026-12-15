# Модели

[Код текущих моделей](../soh/README.md) · [Обучение по статьям](../Notebooks/README.md#от-исходных-данных-до-сравнения)

[recharge_baseline](recharge_baseline) содержит функции подготовки авторского PIKAN, метрики и базовые модели.
Команды обучения и подбора ансамблей описаны в [руководстве по запуску](../benchmarks/README.md).
Актуальные компактные конфигурации и результаты находятся в [каталоге результатов](../processed_results/README.md). В [processed_results/selections](../processed_results/selections) хранятся конфигурации более ранних экспериментов.

| Что посмотреть | Код |
|---|---|
| Табличные и физически информированные модели ReCharge | [soh_models.py](../soh/soh_models.py) |
| Кандидаты для строгого online-протокола Peng | [tuned_models.py](../soh/peng/tuned_models.py) |
| Обучение PIKAN, PINN4SOH и PGKAN из авторских реализаций | [train_author_soh.py](../benchmarks/train_author_soh.py) |
| Переобучение IAW-PI-EKAN на авторском окне заряда | [refit_chemistry_checkpoints.py](../soh/yohannes/refit_chemistry_checkpoints.py) |
