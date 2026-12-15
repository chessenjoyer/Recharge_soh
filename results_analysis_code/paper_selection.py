"""Published model-selection rules used in both the README and the supervisor report."""

from typing import NamedTuple


class PaperSelection(NamedTuple):
    model: str
    datasets: str
    selection: str
    comparison: str
    sources: dict[str, str]


PENG = "https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b"
LIU = "https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee"
WANG = "https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e"
ZHAO = "https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4"
YOHANNES = "https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa"

SELECTION = {
    "Peng": PaperSelection(
        "GBDT, Ridge и TabPFN",
        "XJTU (2C, 3C, R2.5, R3, RW, satellite), TJU (1–3), MIT, HUST.",
        "Авторы заранее задали восемь сочетаний модели и признаков. Для каждой группы модели обучали на батареях разработки. "
        "В Pipeline B параметры нормировки рассчитывали по этим же батареям. Отдельного отбора победителя по валидации для таблицы 10 нет.",
        "На одних тестовых батареях для каждого варианта вычисляли RMSE отдельно по ячейкам, усредняли её по ячейкам и брали медиану пяти запусков. "
        "Жирным выделен минимум среди восьми тестовых RMSE в каждой группе. На XJTU-2C это GBDT с историей (0,830 п.п.), на XJTU-3C — TabPFN на исходных признаках (0,780 п.п.). "
        "С этими минимумами сравниваем ансамбли ReCharge, зафиксированные по валидации.",
        {"Таблица 10": "https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010",
         "Обучение и тест": PENG + "/experiments/bexp50_linear_baseline.py#L126-L155",
         "Варианты GBDT и Ridge": PENG + "/experiments/bexp56_strict_rerun.py#L59-L64",
         "Варианты TabPFN": PENG + "/experiments/bexp60_strict_tabpfn_cpu.py#L13-L24"},
    ),
    "Liu": PaperSelection(
        "PIKAN",
        "XJTU B1–B6, TJU B1–B3, MIT, HUST.",
        "В коде PIKAN_opt улучшение MSE на валидации запускает сохранение эпохи. Отдельный цикл перебирает коэффициенты функции потерь α и β. "
        "Для каждой пары он вызывает прогноз на тесте и сохраняет пару с наименьшей тестовой MAPE. Такой критерий есть в скриптах всех четырёх наборов.",
        "В опубликованной версии скрипта основной цикл XJTU запускает только B6 (satellite). Из кода нельзя установить, как получено каждое число остальных батчей. "
        "Раздел 7.1 репозитория показывает варианты PIKAN отдельными строками. Точные журнальные RMSE и MAPE по этим группам не подтверждены, поэтому в основном сравнении оставлены прочерки.",
        {"PIKAN_opt": LIU + "/Model/PIKAN_opt.py#L224-L249", "XJTU": LIU + "/main_our_models_optimize_XJTU.py#L104-L154",
         "TJU": LIU + "/main_our_models_optimize_TJU.py#L198-L209", "MIT": LIU + "/main_our_models_optimize_MIT.py#L121-L134",
         "HUST": LIU + "/main_our_models_optimize_HUST.py#L122-L135", "Таблица 7.1 репозитория": LIU + "/README.md#71-results-of-regular-experiments-on-four-datasets"},
    ),
    "Wang": PaperSelection(
        "PINN4SOH",
        "XJTU B1–B6, TJU B1–B3, MIT, HUST.",
        "По приложению (Note 3) авторы перебирали глубину, ширину сети и коэффициенты α и β. Выборка для сравнения этих вариантов не указана. "
        "Статья описывает разбиение батарей примерно 6:2:2. В коде тестовые ячейки отложены целиком, пары соседних циклов батарей разработки "
        "случайно разделены 80/20. При новом минимуме валидационной MSE сохраняется модель и вычисляется тестовая ошибка.",
        "Критерий выбора эпохи — валидационная MSE. В таблице 2 приведены тестовые ошибки PINN4SOH по группам. "
        "В offline архив подтверждает округление для десяти групп. Для MIT показатели таблицы 2 расходятся с приложением S6. В online эти числа служат справочным ориентиром.",
        {"Методика статьи": "https://www.nature.com/articles/s41467-024-48779-z",
         "Поиск архитектуры, Note 3": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-48779-z/MediaObjects/41467_2024_48779_MOESM1_ESM.pdf#page=14",
         "Разбиение XJTU": WANG + "/main_XJTU.py#L11-L27", "Загрузчик": WANG + "/dataloader/dataloader.py#L149-L174",
         "Выбор эпохи": WANG + "/Model/Model.py#L277-L314", "Таблица 2": "https://www.nature.com/articles/s41467-024-48779-z/tables/2"},
    ),
    "Zhao": PaperSelection(
        "PGKAN",
        "XJTU и TJU с объединёнными батчами, MIT, HUST.",
        "В приложении авторы указывают, что на валидации настраивали гиперпараметры и выбирали момент остановки. "
        "В коде тест отложен по ячейкам, пары циклов из батарей разработки случайно разделены 80/20. У каждого набора заданы свои параметры. "
        "Тестовую ошибку записывают при снижении валидационной MSE.",
        "Точные пары RMSE и MAPE для четырёх групп в числовом виде не подтверждены. Для TJU приложение указывает 105 батарей разработки и 25 тестовых, "
        "а открытый код и наш повтор дают 104 и 26. Расхождение приходится на третий батч TJU. В остальных трёх группах численности совпали.",
        {"Приложение, таблица I": "https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf",
         "Разбиение TJU": ZHAO + "/train_pgkan_pde.py#L291-L315", "Выбор эпохи": ZHAO + "/Model/PGKAN.py#L679-L701"},
    ),
    "Yohannes": PaperSelection(
        "IAW-PI-EKAN",
        "XJTU/NCM, TJU/NCA, TJU/NCM_NCA, CALCE/LCO, SNL/LFP, HNEI (NCM_LCO в коде), Stanford/NCA, NA-ion.",
        "В основном эксперименте архитектура PI-EKAN задана в конфигурации. Обучение, валидация и тест разделены по батареям. "
        "Эпоху сохраняют при относительном снижении валидационной MSE более чем на 0,1%. В этот момент считают тестовую ошибку. "
        "Опциональный случайный поиск в коде относится к моделям сравнения.",
        "В таблице S4 приведено среднее тестовых ошибок десяти запусков PI-EKAN на каждом наборе. Например, на XJTU это 0,7148 п.п. RMSE и 0,5942% MAPE. "
        "Опубликованные показатели относятся к признакам текущей зарядки. Оба наших online-сценария имеют отдельные условия и сравниваются с S4 справочно.",
        {"Конфигурация сети": YOHANNES + "/main_pi_ekan.py#L5-L43", "Выбор эпохи и тест": YOHANNES + "/util/training.py#L257-L328",
         "Список моделей для поиска": YOHANNES + "/main_baseline.py#L17-L39",
         "Таблицы S1 и S4": "https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx"},
    ),
}
