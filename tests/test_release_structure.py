import ast
import csv
import json
from graphlib import TopologicalSorter

from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS, PROJECT_ROOT, REFIT_PROTOCOL, TABLE71_BLENDS_NAMES


def test_library_imports_do_not_depend_on_commands():
    modules = {
        ".".join(path.relative_to(PROJECT_ROOT).with_suffix("").parts): path
        for path in (PROJECT_ROOT / "soh").rglob("*.py")
    }
    dependencies = {}
    for module, path in modules.items():
        deps = dependencies[module] = set()
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                imports = {item.name for item in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                imports = {node.module, *(f"{node.module}.{item.name}" for item in node.names)}
            else:
                continue
            for name in imports:
                # Peng's pinned upstream repository owns this external module.
                if name.startswith("experiments.bexp50_linear_baseline"):
                    continue
                assert name.split(".")[0] not in {"benchmarks", "experiments", "results_analysis_code"}
            deps.update(imports & modules.keys())
    assert len(tuple(TopologicalSorter(dependencies).static_order())) == len(modules)


def test_full_refit_matches_the_released_recipes():
    protocol = json.loads(REFIT_PROTOCOL.read_bytes())
    with (PROCESSED_RESULTS / "final_replay/liu.csv").open(newline="", encoding="utf-8") as handle:
        published = {row["label"]: row for row in csv.DictReader(handle)}
    assert set(protocol["liu"]) == set(published) == set(TABLE71_BLENDS_NAMES)
    for label, plan in protocol["liu"].items():
        assert plan["recipe"] == published[label]["recipe"]
        assert plan["published_selection_sha256"] == published[label]["selection_sha256"]
        weights = plan["weights_pct"]
        assert sum(weights.values()) == 100
        assert all(weight > 0 for weight in weights.values())
        model_count = len(weights) + (label == "XJTU_B5")
        assert model_count == int(published[label]["model_count"]) <= MAX_ENSEMBLE_MODELS
