"""Paths, data protocols, seeds and experiment settings for ReCharge SoH."""

from dataclasses import dataclass, replace
from math import comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_RESULTS = PROJECT_ROOT / "processed_results"
SUPERVISOR_REPORT_NAME = "SoH_ensembles_supervisor_XJTU.docx"
ARTIFACTS = PROJECT_ROOT / "artifacts"
LIU_COMMIT = "c8087c41e2a31831f9f6518fb03858c38e711bee"
AUTHOR_REFIT_COMMITS = {
    "liu": LIU_COMMIT,
    "wang": "cc3cc5053caf38f04e0665f7f88cb109144d035e",
    "pgkan": "ab77ef14edc4b0c4cafa65771b834950a4292fb4",
}
PGKAN_DATASETS = ("XJTU", "TJU", "MIT", "HUST")
LIU_KAN_LAYER_SHA256 = "870d562780d50b7684c6ae3be72e5558e444d6da3bfbfcc977b6ab34daf6d3e0"
DEFAULT_SEED = 42
MAX_ENSEMBLE_MODELS = 5
SOH_MODES = ("online", "offline")
SOH_SEARCH_MODES = ("online", "offline_scaling", "offline")
SOH_FEATURE_SETS = ("raw", "srl", "history")
SOH_HISTORY_WINDOW = 5
SOH_CYCLE_SCALE = 200.0
SOH_SEARCH_FOLDS = 3
SOH_SEARCH_SEEDS = (42, 43, 44)
SOH_SEARCH_EPOCHS = 35
SOH_SEARCH_BATCH_SIZE = 512
SOH_SEARCH_MAX_PAIRS_PER_EPOCH = 6144
SOH_SEARCH_LR = 0.003
SOH_AUDIT_PREFIXES = (0.25, 0.5, 0.75)
TABPFN_CONTEXT_ROWS = 2048
TABPFN_ESTIMATORS = 2
TABPFN_V3_CHECKPOINT = "tabpfn-v3-regressor-v3_default.ckpt"
TABPFN_V3_SHA256 = "311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301"


@dataclass(frozen=True)
class SoHArchitecture:
    family: str
    width: int = 0
    depth: int = 0
    pde: float = 0.0
    direction: float = 0.0

    @property
    def name(self):
        if self.family in {"ridge", "histgb", "tabpfn"}:
            return self.family
        controls = "_data" if not self.pde else ""
        return f"{self.family}_{self.width}x{self.depth}{controls}"


SOH_ARCHITECTURES = (
    SoHArchitecture("ridge"),
    SoHArchitecture("histgb"),
    SoHArchitecture("wang", 32, 2),
    SoHArchitecture("wang", 32, 2, pde=0.03, direction=0.3),
    SoHArchitecture("wang", 60, 3),
    SoHArchitecture("wang", 60, 3, pde=0.03, direction=0.3),
    SoHArchitecture("kan", 16, 1),
    SoHArchitecture("kan", 16, 1, pde=0.03, direction=0.3),
    SoHArchitecture("kan", 24, 2),
    SoHArchitecture("kan", 24, 2, pde=0.03, direction=0.3),
)
SOH_TABPFN = SoHArchitecture("tabpfn")


@dataclass(frozen=True)
class MITModelConfig:
    features: str
    depth: int
    iterations: int
    weight_by_cell: bool = True


@dataclass(frozen=True)
class XJTUModelSetup:
    name: str
    view: str
    depth: int = 6


@dataclass(frozen=True)
class B1NetworkConfig:
    model: str
    view: str
    trend: float


@dataclass(frozen=True)
class PhysicsHybridConfig:
    residual: bool
    physical_weight: float
    correction_limit: float = .012
    law: str = "sign"


@dataclass(frozen=True)
class NeuralFilterConfig:
    nonnegative: bool
    balance: float
    recovery_limit: float = 0.


@dataclass(frozen=True)
class NCMNetworkConfig:
    model: str
    lr: float
    window: int = 1
    physics: float = 0.0
    epochs: int = 150
    batch: int = 512

AUTHOR_HONEST_BLENDS_PIKAN = 'Author_PIKAN_medium'
AUTHOR_HONEST_BLENDS_EXTRAS = ('Offline_HistGB', 'Offline_PolyRidge', 'Offline_TrendKernel')
AUTHOR_HONEST_BLENDS_HIST_GRID = {
    'Offline_HistGB_shallow': dict(max_leaf_nodes=15, min_samples_leaf=8, max_iter=350, l2_regularization=0.35),
    'Offline_HistGB_deep': dict(max_leaf_nodes=39, min_samples_leaf=12, max_iter=330, l2_regularization=0.25),
}
AUTHOR_HONEST_BLENDS_RECOVERY_GRID = {
    'PhysicalFilter_recovery15': NeuralFilterConfig(True, 0.08, 0.0015),
    'PhysicalFilter_recovery50': NeuralFilterConfig(True, 0.08, 0.005),
}
AUTHOR_HONEST_BLENDS_TRACKS = ('causal', 'offline')
AUTHOR_HONEST_BLENDS_TUNED = {
    'causal': ('XJTU_B1', 'XJTU_B2', 'XJTU_B5', 'TJU_B3', 'HUST'),
    'offline': ('XJTU_B1', 'XJTU_B3', 'XJTU_B4', 'XJTU_B6', 'TJU_B3', 'HUST'),
}
AUTHOR_HONEST_BLENDS_MAX_PAIRS = 4500

CAUSAL_BLEND_SEARCH_MODELS = ('CatBoost_raw', 'CatBoost_history', 'HistGB_physical', 'Ridge_charge', 'PhysicsKAN')
CAUSAL_BLEND_SEARCH_POLICIES = ('none', 'mean3', 'ema55', 'linear5')
CAUSAL_BLEND_SEARCH_SIGNALS = (
    'voltage mean',
    'voltage std',
    'voltage kurtosis',
    'voltage skewness',
    'CC Q',
    'CC charge time',
    'voltage slope',
    'voltage entropy',
    'current mean',
    'current std',
    'current kurtosis',
    'current skewness',
    'CV Q',
    'CV charge time',
    'current slope',
    'current entropy',
)
CAUSAL_BLEND_SEARCH_CHARGE = (
    'cycle',
    'sqrt_cycle',
    'charge_sum',
    'charge_time_sum',
    'charge_cv_share',
    'time_cv_share',
    'cc_charge_rate',
    'cv_charge_rate',
    'CC Q',
    'CV Q',
    'CC charge time',
    'CV charge time',
    'short_CC Q',
    'short_CV Q',
    'short_CC charge time',
    'short_CV charge time',
    'voltage mean',
    'voltage std',
    'voltage slope',
    'current mean',
    'current std',
)
CAUSAL_BLEND_SEARCH_GRID = tuple(range(101))
CAUSAL_BLEND_SEARCH_EPOCHS = 75

COMPACT_ENSEMBLES_GROUPS = ('XJTU_B2', 'XJTU_B4', 'XJTU_B5', 'TJU_B1')
COMPACT_ENSEMBLES_COMMON = (
    'CatBoost_raw',
    'CatBoost_history',
    'HistGB_physical',
    'PhysicsKAN',
    'NeuralFilter',
    'ExtraTrees_history',
    'MLP_history',
)
COMPACT_ENSEMBLES_CAUSAL_PIKAN = ('PIKAN_Medium_retrained', 'PIKAN_Opt_retrained', 'PIKAN_Opt_soft_age')
COMPACT_ENSEMBLES_OFFLINE = (
    'Author_PIKAN_medium',
    'Offline_PolyRidge',
    'Offline_TrendKernel',
    'Offline_HistGB_shallow',
)
COMPACT_ENSEMBLES_TRANSFER_MODELS = ('TransferCatBoost', 'TransferRidge', 'TransferExtraTrees')
COMPACT_ENSEMBLES_SMOOTHER = (32, 0, 0)

CROSS_DATASET_CALIBRATION_CONTROLS = ('guarded', 'previous_opt', 'soft_opt')
CROSS_DATASET_CALIBRATION_VARIANTS = ('median', 'neural')
CROSS_DATASET_CALIBRATION_PROTOCOL = {
    'epochs': 65,
    'max_rows_per_cell': 300,
    'seed': 137,
    'adjustment_limit': 0.02,
    'shrink': 0.65,
}

FINAL_BENCHMARK_REPORT_FIELDS = (
    'label',
    'dataset',
    'group',
    'recipe',
    'author_rmse',
    'author_mape',
    'full_rmse',
    'full_mape',
    'table_rmse',
    'table_mape',
    'workbook_rmse',
    'workbook_mape',
    'test_cells',
    'matched_rows',
    'full_rows',
    'locked_sha256',
    'source',
    'track',
)
FINAL_BENCHMARK_REPORT_ERRORS = ('author_rmse', 'author_mape')
FINAL_BENCHMARK_REPORT_LIMITS = ('workbook_rmse', 'workbook_mape')

FULL_HISTORY_POLICIES = ('none', 'ema55', 'center7', 'center15')
FULL_HISTORY_ADDED = ('ExtraTrees_history', 'MLP_history', 'Offline_PolyRidge', 'Offline_TrendKernel')
FULL_HISTORY_SEED_RECORD = {
    'models': DEFAULT_SEED,
    'pikan_pair_shuffle': 420,
    'filter_row_shuffle': DEFAULT_SEED + 600,
    'filter_pair_sampling': DEFAULT_SEED + 800,
    'folds': 'fixed battery membership; GroupKFold fallback is deterministic',
}
FULL_HISTORY_PROFILES_CV_FIELDS = [0, 1, 4, 5, 8, 9, 12, 13]

GROUP_ENSEMBLES_OPT = 'PIKAN_Opt_retrained'
GROUP_ENSEMBLES_OPT_SNAPSHOTS = (45, 60, 75)
GROUP_ENSEMBLES_PHYSICS = (0.001, 0.001)
GROUP_ENSEMBLES_BEAM = 3
GROUP_ENSEMBLES_MED = 'PIKAN_Medium_retrained'
GROUP_ENSEMBLES_FILTERS = ('PhysicalFilter', 'PhysicalFilter_no_recovery')

HISTORY_GUARD_TARGETS = ('XJTU_B2', 'TJU_B1')
HISTORY_GUARD_POLICIES = {
    'center5': ('center5',),
    'center7': ('center7',),
    'center11': ('center11',),
    'center15': ('center15',),
    'center21': ('center21',),
    'center31': ('center31',),
    'center51': ('center51',),
    'bend8': (8, 0, 0),
    'bend32': (32, 0, 0),
    'bend128': (128, 0, 0),
    'robust32': (32, 0, 0.003),
    'robust128': (128, 0, 0.003),
    'robust512': (512, 0, 0.006),
    'weak_rise': (16, 2, 0.006),
}

MIT_CONFIRM_SEEDS = tuple(range(10))
MIT_CONFIRM_FILTERS = ((1, 0), (3, 0), (5, 1), (9, 1))
MIT_CONFIRM_KEYS = ['cell', 'cycle']
MIT_CONFIRM_SIGNALS = (
    'CC Q',
    'CV Q',
    'CC charge time',
    'CV charge time',
    'voltage mean',
    'voltage std',
    'voltage slope',
    'current mean',
    'current std',
)
MIT_CONFIRM_GRID = (
    MITModelConfig('baseline', 6, 650, False),
    MITModelConfig('baseline', 8, 750),
    MITModelConfig('physical', 6, 650),
    MITModelConfig('physical', 8, 750),
    MITModelConfig('physical', 8, 1100),
    MITModelConfig('long_history', 6, 650),
    MITModelConfig('long_history', 8, 750),
    MITModelConfig('long_history', 8, 1100),
)

LIU_REPO = ARTIFACTS / 'article_sources/upstream_pikan'
LIU_OUT = ARTIFACTS / 'pikan_table71'
LIU_XJTU = ('2C', '3C', 'R2.5', 'R3', 'RW', 'satellite')
LIU_TJU = ('Dataset_1_NCA_battery', 'Dataset_2_NCM_battery', 'Dataset_3_NCM_NCA_battery')
LIU_MIT = ('2017-05-12', '2017-06-30', '2018-04-12')
LIU_AUTHOR_JUMPS = {'XJTU': 0.05, 'TJU': 0.07, 'MIT': 0.05, 'HUST': 0.1}

TABLE71_BLENDS_KEYS = ['cell', 'cycle', 'next_cycle']
TABLE71_BLENDS_MODEL_NAMES = (
    'CatBoost_raw',
    'CatBoost_combined',
    'HistGB_combined',
    'Ridge_normalized',
    'TrendKernel',
    'PhysicsKAN',
)
TABLE71_BLENDS_POLICIES = ('none', 'mean3', 'ema55', 'median3', 'linear5', 'linear9', 'linear15')
TABLE71_BLENDS_EPOCHS = 85
TABLE71_BLENDS_FIXED_WEIGHTS = (0.25, 0.5, 0.75)
TABLE71_CHALLENGERS_MODELS = (
    ('PolyRidge', 'normalized'),
    ('HistGB', 'normalized'),
    ('HistGB', 'combined'),
    ('CatBoost', 'normalized'),
    ('CatBoost', 'combined'),
    ('CatBoost', 'raw'),
)
TABLE71_CHALLENGERS_FILTERS = ((1, 0), (3, 0), (5, 1), (9, 1))
TABLE71_CHALLENGERS_MAX_FIT_ROWS = 50000
TABLE71_FILTERS_POLICIES = (
    'none',
    'mean2',
    'mean3',
    'mean5',
    'median3',
    'median5',
    'triangular3',
    'ema55',
    'ema75',
    'linear5',
    'linear9',
)

VALIDATION_UPGRADE_SOFT_OPT = 'PIKAN_Opt_soft_age'
VALIDATION_UPGRADE_SNAPSHOTS = (70, 95, 120)

WIDE_BLENDS_ADDED = ('ExtraTrees_history', 'MLP_history')
WIDE_BLENDS_PHYSICAL_FILTERS = ('PhysicalFilter', 'PhysicalFilter_no_recovery')
WIDE_BLENDS_MIN_SIZE = 5
WIDE_BLENDS_MAX_SIZE = 10

XJTU_B1_CHARGE_CURVES_LABEL = 'XJTU_B1'
XJTU_B1_CHARGE_CURVES_ARCHITECTURES = ('ChargeResidualCNN', 'ChargeAttention')
XJTU_B1_CHARGE_CURVES_SNAPSHOTS = (35, 65, 100)
XJTU_B1_CHARGE_CURVES_SEEDS = (42, 113, 271)
XJTU_B1_CHARGE_CURVES_POLICIES = ('none', 'linear5', 'mean3')
XJTU_B1_ROBUST_LOSS_LABEL = 'XJTU_B1'
XJTU_B1_ROBUST_LOSS_SNAPSHOTS = (90, 130, 170)
XJTU_B1_ROBUST_LOSS_LOSSES = ('RelativeHuber', 'SmoothedMAPE')
XJTU_B1_ROBUST_LOSS_POLICIES = ('none', 'center15', 'center31', 'shape')
XJTU_B1_ROBUST_LOSS_CONTROL = 'tuned_pikan'
XJTU_BATCH_IMPROVEMENT_TRACKS = ('causal', 'retrospective')
XJTU_BATCH_IMPROVEMENT_SNAPSHOTS = (70, 105, 140)
XJTU_BATCH_IMPROVEMENT_NEW_OPT = 'PIKAN_Opt_sensor_calibrated'
XJTU_BATCH_IMPROVEMENT_TABULAR = ('SensorRidge', 'SensorCatBoost_shallow', 'SensorCatBoost_deep', 'SensorHistGB')
XJTU_BATCH_IMPROVEMENT_CHANGE = ('ChangeRidge', 'ChangeHistGB')
XJTU_BATCH_IMPROVEMENT_CYCLE_ADAPTIVE = 'CycleAdaptive'
XJTU_CONFIRM_SEEDS = tuple(range(10))
XJTU_CONFIRM_FILTERS = ('none', 'mean3', 'ema55', 'linear5', 'linear9')
XJTU_CONFIRM_GRID = (
    XJTUModelSetup('CatBoost', 'raw', 4),
    XJTUModelSetup('CatBoost', 'raw'),
    XJTUModelSetup('CatBoost', 'physical', 4),
    XJTUModelSetup('CatBoost', 'physical'),
    XJTUModelSetup('CatBoost', 'long_history', 4),
    XJTUModelSetup('CatBoost', 'charge', 5),
    XJTUModelSetup('CatBoost', 'normalized', 4),
    XJTUModelSetup('CatBoost', 'normalized'),
    XJTUModelSetup('CatBoost', 'hybrid', 4),
    XJTUModelSetup('CatBoost', 'hybrid'),
    XJTUModelSetup('ExtraTrees', 'normalized'),
    XJTUModelSetup('ExtraTrees', 'hybrid'),
)
XJTU_CONFIRM_CHARGE_COLUMNS = (
    'CC Q',
    'CV Q',
    'CC charge time',
    'CV charge time',
    'cycle',
    'charge_sum',
    'charge_time_sum',
    'charge_cv_share',
    'time_cv_share',
    'cc_charge_rate',
    'cv_charge_rate',
    'short_CC Q',
    'short_CV Q',
    'short_CC charge time',
    'short_CV charge time',
)
XJTU_CONFIRM_CAUSAL_GRID = (
    XJTUModelSetup('CatBoost', 'baseline', 4),
    XJTUModelSetup('CatBoost', 'baseline'),
    XJTUModelSetup('CatBoost', 'physical', 4),
    XJTUModelSetup('CatBoost', 'physical'),
    XJTUModelSetup('CatBoost', 'long_history', 4),
    XJTUModelSetup('CatBoost', 'charge', 5),
)
XJTU_SHAPE_SMOOTHING_SETTINGS = (
    (32, 0, 0),
    (512, 0, 0),
    (4096, 0, 0),
    (512, 0, 0.006),
    (512, 120, 0.006),
    (4096, 120, 0.006),
)
XJTU_SHAPE_SMOOTHING_RECIPES = ('incumbent', 'previous_round', 'best_validation', 'tuned_pikan')
XJTU_SHARED_CURRENT_SNAPSHOTS = (48, 76, 104)
XJTU_SHARED_CURRENT_SHARED = 'PIKAN_Opt_4A'
XJTU_TRANSFER_PHYSICS_OPT = 'PIKAN_Opt_small_minibatch'
XJTU_TRANSFER_PHYSICS_EPOCHS = (65, 100, 135)
XJTU_TRANSFER_PHYSICS_LOSS_GRID = {'pde': (0.003, 0.03), 'balanced': (0.03, 0.3)}
XJTU_TRANSFER_PHYSICS_POOLED = ('TransferCatBoost', 'TransferRidge', 'TransferExtraTrees', 'TransferChangeRidge')
XJTU_TRANSFER_PHYSICS_TEMPLATES = ('LocalCurve', 'SharedCurve', 'LocalShapeCurve', 'SharedShapeCurve')
XJTU_TRANSFER_PHYSICS_CV_MODELS = ('CVMonotone', 'CVUnconstrained')
XJTU_TRANSFER_PHYSICS_PRIOR = 'PriorBlend'
XJTU_TRANSFER_PHYSICS_LAST = 'PreviousRound'
XJTU_TRANSFER_PHYSICS_LOCAL = 'PreviousOptStandalone'
XJTU_B1_CELLWISE_UPGRADE_OUT = ARTIFACTS / 'xjtu_b1_cellwise_upgrade'
XJTU_B1_CELLWISE_UPGRADE_FILTERS = ((1, 0), (5, 0), (5, 1), (15, 1), (31, 1))
XJTU_B1_GPU_UPGRADE_OUT = ARTIFACTS / 'xjtu_b1_gpu_upgrade'
XJTU_B1_GPU_UPGRADE_FILTERS = ((1, 0), (5, 1), (15, 1), (31, 1))
XJTU_B1_GPU_UPGRADE_EPOCHS = 120
XJTU_B1_GPU_UPGRADE_CONFIGS = (
    B1NetworkConfig('KAN', 'author', 0),
    B1NetworkConfig('KAN', 'author', 0.25),
    B1NetworkConfig('KAN', 'physical', 0.25),
    B1NetworkConfig('KAN', 'joint', 0.25),
    B1NetworkConfig('MLP', 'author', 0.25),
    B1NetworkConfig('MLP', 'physical', 0.25),
    B1NetworkConfig('MLP', 'joint', 0.25),
    B1NetworkConfig('MLP', 'history', 0.25),
)
XJTU_BASELINES_RAW = PROJECT_ROOT / 'data/raw/batterylife_v4'
XJTU_BASELINES_OUT = PROJECT_ROOT / 'artifacts/batterylife_xjtu_v4'
XJTU_BASELINES_ARCHIVES = {
    'XJTU.zip': '328f66003d3f3bf0b8e72a0259633dae',
    'Life labels.zip': '75915ef17f86bf295ab272409a1317ea',
}
XJTU_BASELINES_MAX_PREFIX = 100
XJTU_BASELINES_PREFIXES = (1, 10, 25, 50, 100)
XJTU_BASELINES_SPLITS = ('train', 'val', 'test')
XJTU_MATCHED_UPGRADE_OUT = PROJECT_ROOT / 'artifacts/xjtu_matched_upgrade'
XJTU_MATCHED_UPGRADE_PRIOR = PROJECT_ROOT / 'artifacts/xjtu_peng2026_benchmark'
XJTU_MATCHED_UPGRADE_FILTERS = ((1, 0), (5, 0), (5, 1), (11, 1), (21, 1))
XJTU_NCM_COMPACT_OUTPUT = PROJECT_ROOT / 'artifacts' / 'xjtu_ncm_compact'
XJTU_NCM_FULL_HISTORY_OUT = PROJECT_ROOT / 'artifacts' / 'xjtu_ncm_full_history'
XJTU_NCM_FULL_HISTORY_LOCAL_WINDOW = 10
XJTU_NCM_MODEL_REFRESH_OUT = PROJECT_ROOT / 'artifacts' / 'xjtu_ncm_model_refresh'
XJTU_NCM_REGIMES_REGIMES = ('2C', '3C', 'R2.5')
XJTU_NCM_REGIMES_PROFILE_SEGMENTS = 4
XJTU_NCM_REGIMES_PROFILE = 'ProfileCurveNeighbor3 + past11'
XJTU_NCM_REGIMES_RELEASE = PROJECT_ROOT / 'processed_results' / 'pi_ekan'
XJTU_NCM_REGIMES_OUT = PROJECT_ROOT / 'artifacts' / 'xjtu_ncm_regimes'
XJTU_PENG2026_BENCHMARK_AUTHOR = PROJECT_ROOT / 'artifacts/article_sources/peng_srl_soh'
XJTU_PENG2026_COMMIT = '27306249f439c68c06bdd0f6a8f9fb23cda8aa7b'
WANG_DATA_COMMIT = 'cc3cc5053caf38f04e0665f7f88cb109144d035e'
XJTU_PENG2026_BENCHMARK_CSV_ROOT = PROJECT_ROOT / 'artifacts/article_sources/wang_pinn4soh_full/data'
XJTU_PENG2026_BENCHMARK_OUT = PROJECT_ROOT / 'artifacts/xjtu_peng2026_benchmark'
XJTU_PENG2026_BENCHMARK_SEEDS = range(5)
XJTU_PENG2026_BENCHMARK_XJTU_BATCHES = ('2C', '3C', 'R2.5', 'R3', 'RW', 'satellite')
XJTU_PHYSICS_MATCHED_OUT = PROJECT_ROOT / 'artifacts/xjtu_physics_matched'
XJTU_PHYSICS_MATCHED_FEATURES = (
    'C_Time',
    'V_Slope',
    'V_Std',
    'V_Kurt',
    'V_Skew',
    'V_Entropy',
    'V_Curv',
    'cycle_index',
)
XJTU_PIEKAN_ARTICLE_AUDIT_OUT = PROJECT_ROOT / 'artifacts/xjtu_physics_matched'
XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR = PROJECT_ROOT / 'artifacts/article_sources/yohannes_pi_ekan'
XJTU_PIEKAN_MATCHED_BENCHMARK_OUT = PROJECT_ROOT / 'artifacts/xjtu_piekan_matched_benchmark'
XJTU_PIEKAN_MATCHED_BENCHMARK_SEEDS = range(43, 53)
XJTU_PIKAN_MATCHED_UPGRADE_OUT = ARTIFACTS / 'xjtu_pikan_matched_upgrade'
XJTU_PIKAN_MATCHED_UPGRADE_DATA = ARTIFACTS / 'pikan_reference/author_loader_tensors.npz'
XJTU_RW_FILTER_BLEND_AUDIT_FILTERS = {
    'NeuralFilter': NeuralFilterConfig(False, 0),
    'PhysicalFilter_no_recovery': NeuralFilterConfig(True, 0.08),
    'PhysicalFilter': NeuralFilterConfig(True, 0.08, 0.003),
}
XJTU_RW_FILTER_BLEND_AUDIT_LARGE_TRAIN = dict(batch_size=1024, max_batches=8)
XJTU_RW_NEURAL_FILTER_HISTORY = (1, 3, 6, 10)
XJTU_RW_NEURAL_FILTER_SCALE = 0.01
XJTU_RW_NEURAL_FILTER_EPOCHS = 135
XJTU_RW_NEURAL_FILTER_CONFIGS = (
    NeuralFilterConfig(False, 0),
    NeuralFilterConfig(True, 0),
    NeuralFilterConfig(True, 0.08),
    NeuralFilterConfig(True, 0.3),
    NeuralFilterConfig(True, 0.7),
)
XJTU_RW_NEURAL_FILTER_RECOVERY_CONFIGS = (
    NeuralFilterConfig(False, 0),
    NeuralFilterConfig(True, 0),
    NeuralFilterConfig(True, 0.08),
    NeuralFilterConfig(True, 0.08, 0.0015),
    NeuralFilterConfig(True, 0.08, 0.003),
    NeuralFilterConfig(True, 0.3, 0.003),
)
XJTU_RW_NEURAL_FILTER_SMOOTHERS = ('none', 'mean3', 'median3', 'ema55', 'linear5', 'linear9')
XJTU_RW_PHYSICS_HYBRID_SEEDS = tuple(range(10))
XJTU_RW_PHYSICS_HYBRID_ANCHOR = 'CatBoost'
XJTU_RW_PHYSICS_HYBRID_LAGS = (8, 20)
XJTU_RW_PHYSICS_HYBRID_BURN_IN = 20
XJTU_RW_PHYSICS_HYBRID_TOLERANCE = 0.0015
XJTU_RW_PHYSICS_HYBRID_EPOCHS = 180
XJTU_RW_PHYSICS_HYBRID_LABEL_SCALE = 0.03
XJTU_RW_PHYSICS_HYBRID_GRID = (
    PhysicsHybridConfig(False, 0),
    PhysicsHybridConfig(False, 0.25),
    PhysicsHybridConfig(False, 1),
    PhysicsHybridConfig(True, 0),
    PhysicsHybridConfig(True, 0.25),
    PhysicsHybridConfig(True, 1),
    PhysicsHybridConfig(True, 0, 0.025),
    PhysicsHybridConfig(True, 0.25, 0.025),
)
XJTU_TRANSFORMER_PIKAN_2C_OUT = ARTIFACTS / 'xjtu_transformer_pikan_2c'
XJTU_TRANSFORMER_PIKAN_2C_INPUT_SPLITS = ('train', 'validation', 'test')
XJTU_TRANSFORMER_PIKAN_2C_MODELS = {
    'Transformer L1': NCMNetworkConfig('Transformer', lr=0.002, window=1, epochs=135, batch=256),
    'Transformer L10': NCMNetworkConfig('Transformer', lr=0.002, window=10, epochs=135, batch=256),
    'PI-Transformer L10': NCMNetworkConfig('Transformer', lr=0.002, window=10, physics=1, epochs=135, batch=256),
}

CHECK_RELEASE_REPO = PROCESSED_RESULTS.parent
CHECK_RELEASE_SCOPES = ('rmse', 'mape')
CHECK_RELEASE_EPSILON = 1e-12

REPLAY_YOHANNES_COMMIT = '40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa'
REPLAY_LIU_BANKS = {
    'XJTU_B1': 'xjtu_transfer_physics/b1_robust_loss',
    'XJTU_B3': 'full_history_compact_shards/a/XJTU_B3',
    'XJTU_B6': 'xjtu_transfer_physics/retrospective/XJTU_B6',
    'TJU_B2': 'full_history_profiles/TJU_B2',
    'TJU_B3': 'full_history_profiles/TJU_B3',
    'MIT': 'full_history_compact_shards/e/MIT',
    'HUST': 'full_history_profiles/HUST',
}
REPLAY_REFIT_GROUPS = {'XJTU_B3', 'TJU_B2', 'TJU_B3', 'MIT', 'HUST'}
REPLAY_TARGET_KEY = ['cell', 'cycle']
REPLAY_METRICS = ['rmse', 'mape']
BENCHMARK_PROTOCOLS = ("both", "liu", "yohannes")
BENCHMARK_THREADS = 2
BENCHMARK_TOLERANCE = 1e-6
ARTICLE_SOURCES = Path("article_sources")
LIU_CHECKOUT = ARTICLE_SOURCES / "upstream_pikan"
LIU_SNAPSHOT = ARTICLE_SOURCES / "pikan"
YOHANNES_CHECKOUT = ARTICLE_SOURCES / "yohannes_pi_ekan"
REFIT_PROTOCOL = PROCESSED_RESULTS / "final_replay/refit_protocol.json"

SUMMARY_METRICS = ('rmse', 'mape')
SUMMARY_DISPLAY_COMPONENTS = {
    'Author_PIKAN_medium': 'PIKAN Medium (авторы)',
    'CatBoost_history': 'CatBoost по истории',
    'CatBoost_raw': 'CatBoost по циклу',
    'ExtraTrees_history': 'ExtraTrees по истории',
    'HistGB_physical': 'HistGB с физ. признаками',
    'MLP_history': 'MLP по истории',
    'Offline_HistGB_shallow': 'HistGB по профилю',
    'Offline_PolyRidge': 'Полиномиальный Ridge',
    'Offline_TrendKernel': 'TrendKernel по полной записи',
    'PIKAN_Medium_retrained': 'PIKAN Medium',
    'PIKAN_Opt_small_minibatch': 'PIKAN Opt, малый батч',
    'PIKAN_Opt_soft_age': 'PIKAN Opt soft-age',
    'ProfileCurveNeighbor1': 'Профильный KNN-1',
    'ProfileCurveNeighbor3': 'Профильный KNN-3',
    'ProfileCurveNeighbor3 + past11': 'Профильный KNN-3 (сглаживание 11)',
    'ProfileSplineRidge': 'Профильный Ridge со сплайнами',
    'RelativeAgeSpline': 'Сплайн по возрасту',
}

PLOT_BENCHMARK_FIGURES = PROJECT_ROOT / 'Figures'
PLOT_BENCHMARK_PAPER_SOURCE = (
    'https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets'
)
PLOT_BENCHMARK_INK = '#172b38'
PLOT_BENCHMARK_MUTED = '#48606c'
PLOT_BENCHMARK_GRID = '#e2e9ec'
PLOT_BENCHMARK_TEAL = '#007c77'
PLOT_BENCHMARK_PURPLE = '#6845ae'
PLOT_BENCHMARK_ORANGE = '#b05b1b'
PLOT_BENCHMARK_TRACE_COHORTS = ('XJTU_B2', 'XJTU_B6')

REFRESH_NOTEBOOK_DEFAULT = PROCESSED_RESULTS.parent / 'Notebooks' / 'PIKAN_table_7_1.ipynb'

SOURCES_ROOT = Path('artifacts/article_sources/pikan')
SOURCES_SOURCE_FILES = (
    'Model/efficient_kan.py',
    'Model/PIKAN_opt.py',
    'utils/util.py',
    'main_our_models_optimize_XJTU.py',
    'README.md',
)

PREPARE_SOURCES_UPSTREAM_URL = 'https://github.com/USTC-AI4EEE/PIKAN.git'
PREPARE_SOURCES_SOURCE_PATHS = (
    'Data',
    'Model',
    'dataloader',
    'utils',
    'pretrained_models',
    'processed_results',
    'results_analysis_code',
)

ALL_BLEND_SUBSETS_CANDIDATES = (*CAUSAL_BLEND_SEARCH_MODELS, *XJTU_RW_FILTER_BLEND_AUDIT_FILTERS)

AUTHOR_HONEST_BLENDS_AUTHOR_GRID = {
    AUTHOR_HONEST_BLENDS_PIKAN: (0.001, 0.001, 95),
    'Author_PIKAN_pde': (0.01, 0.001, 65),
    'Author_PIKAN_shape': (0.001, 0.01, 65),
}

CAUSAL_BLEND_SEARCH_OUT = LIU_OUT / 'causal_blend_search'

CROSS_DATASET_CALIBRATION_OUT = LIU_OUT / 'neural_calibration_other_datasets'

FINAL_BENCHMARK_REPORT_OUT = LIU_OUT / 'neural_benchmark_report'
FINAL_BENCHMARK_REPORT_XJTU = LIU_OUT / 'xjtu_transfer_physics'

FULL_HISTORY_OUT = LIU_OUT / 'full_history_retrain'

GROUP_ENSEMBLES_OUT = LIU_OUT / 'group_ensembles'
GROUP_ENSEMBLES_PIKAN_MODELS = {GROUP_ENSEMBLES_MED, GROUP_ENSEMBLES_OPT}

HISTORY_GUARD_OUT = LIU_OUT / 'history_guard'

MIT_CONFIRM_OUT = LIU_OUT / 'mit_confirm'

REPRODUCTION_AUDIT_OUT = LIU_OUT / 'reproduction_audit'

LIU_COHORTS = [
    *(('XJTU', i, batch, 2.0) for i, batch in enumerate(LIU_XJTU)),
    *(('TJU', i, batch, cap) for i, (batch, cap) in enumerate(zip(LIU_TJU, (3.5, 3.5, 2.5), strict=True))),
    ('MIT', None, 'all', 1.1),
    ('HUST', None, 'all', 1.1),
]

TABLE71_BLENDS_OUT = LIU_OUT / 'pikan_blends'

VALIDATION_UPGRADE_OUT = LIU_OUT / 'validation_upgrade'

XJTU_BATCH_IMPROVEMENT_OUT = LIU_OUT / 'xjtu_batch_improvement'
XJTU_CONFIRM_OUT = LIU_OUT / 'xjtu_confirm'
XJTU_TRANSFER_PHYSICS_OUT = LIU_OUT / 'xjtu_transfer_physics'
XJTU_PENG2026_BENCHMARK_ARCHIVES = XJTU_PENG2026_BENCHMARK_AUTHOR / 'results/battery'
XJTU_PIEKAN_MATCHED_BENCHMARK_CSV = (
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR / 'DataSet/XJTU (NCM)/PS-BO Window Selected'
)
XJTU_PIEKAN_MATCHED_BENCHMARK_ARCHIVE = (
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR / 'Results/SOH_estimation/IAW_PI_EKAN_SOH/NCM'
)
XJTU_RW_NEURAL_FILTER_OUT = LIU_OUT / 'rw_physics_neural_filter'
XJTU_RW_PHYSICS_HYBRID_OUT = LIU_OUT / 'rw_physics_hybrid'
XJTU_RW_PHYSICS_HYBRID_RATE_GRID = tuple((replace(config, law='rate') for config in XJTU_RW_PHYSICS_HYBRID_GRID))

FULL_HISTORY_HYBRID_TABLE = FULL_HISTORY_OUT.parent
FULL_HISTORY_PROFILES_ROOT = FULL_HISTORY_OUT.parent / 'full_history_profiles'

TABLE71_BLENDS_NAMES = tuple((f'{d}_B{i + 1}' if i is not None else d for d, i, _, _ in LIU_COHORTS))

WIDE_BLENDS_MODELS = (*ALL_BLEND_SUBSETS_CANDIDATES, *WIDE_BLENDS_ADDED)

XJTU_B1_CHARGE_CURVES_FOLDER = XJTU_TRANSFER_PHYSICS_OUT / 'b1_charge_curves'
XJTU_B1_ROBUST_LOSS_FOLDER = XJTU_TRANSFER_PHYSICS_OUT / 'b1_robust_loss'
XJTU_SHAPE_SMOOTHING_SOURCE = XJTU_TRANSFER_PHYSICS_OUT / 'retrospective'
XJTU_SHAPE_SMOOTHING_RESULTS = XJTU_TRANSFER_PHYSICS_OUT / 'shape_smoothing'
XJTU_SHARED_CURRENT_RESULTS = XJTU_TRANSFER_PHYSICS_OUT / 'shared_current_pikan'
XJTU_PIEKAN_ARTICLE_AUDIT_REFERENCE = {
    'PI-EKAN': XJTU_PIEKAN_MATCHED_BENCHMARK_ARCHIVE,
    'EKAN': 'EKAN_SOH',
    'PINN': 'PINN_MLP_SOH',
    'BC-PINN': 'BC_PINN',
    'Transformer': 'Transformer_SOH',
    'LSTM': 'LSTM_SOH',
    'LSTM-KAN': 'LSTM_KAN_SOH',
    'RNN-KAN': 'RNN_KAN_SOH',
}
XJTU_RW_FILTER_BLEND_AUDIT_OUT = CAUSAL_BLEND_SEARCH_OUT / 'all_filter_blend_audit'
XJTU_RW_FILTER_BLEND_AUDIT_RW = CAUSAL_BLEND_SEARCH_OUT / 'XJTU_B5_filter_audit'

CROSS_DATASET_CALIBRATION_GROUPS = tuple((label for label in TABLE71_BLENDS_NAMES if not label.startswith('XJTU')))

FULL_HISTORY_HYBRID_OUTPUT = FULL_HISTORY_HYBRID_TABLE / 'full_history_hybrid'

WIDE_BLENDS_OUT = XJTU_RW_FILTER_BLEND_AUDIT_OUT.parent / 'wide_blend_5_to_10'
WIDE_BLENDS_COUNT = (
    sum((comb(len(WIDE_BLENDS_MODELS), size) for size in range(WIDE_BLENDS_MIN_SIZE, WIDE_BLENDS_MAX_SIZE + 1)))
)

XJTU_B1_CHARGE_CURVES_ARTIFACT = XJTU_B1_CHARGE_CURVES_FOLDER / 'charge_only.npz'
XJTU_BATCH_IMPROVEMENT_GROUPS = tuple((name for name in TABLE71_BLENDS_NAMES if name.startswith('XJTU')))

AUTHOR_HONEST_BLENDS_OUT = WIDE_BLENDS_OUT.parent / 'author_pikan_blends'

XJTU_SHARED_CURRENT_FAMILY = tuple((XJTU_BATCH_IMPROVEMENT_GROUPS[index] for index in (0, 2, 3, 5)))
