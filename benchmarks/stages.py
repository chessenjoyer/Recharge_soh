"""Inputs, outputs and training commands for the SoH experiments."""

import csv

from soh.constants import (
    LIU_CHECKOUT, LIU_SNAPSHOT, PROCESSED_RESULTS, PROJECT_ROOT, SUPERVISOR_REPORT_NAME,
    TABPFN_V3_CHECKPOINT, YOHANNES_CHECKOUT,
)


def author_commands(artifacts, output, pgkan, author_device):
    """Group training jobs by the recorded device unless the caller specifies one."""
    jobs = {}
    devices = {}
    if author_device == "release":
        with (PROCESSED_RESULTS / "author_refit/metrics.csv").open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                if row["device"] not in {"cpu", "cuda"}:
                    raise ValueError(f"Unexpected training device for {row['author']} {row['group']}")
                devices.setdefault(row["author"], {}).setdefault(row["device"], []).append(row["group"])
        for author, size in (("liu", 11), ("wang", 11), ("pgkan", 4)):
            groups = [g for portion in devices[author].values() for g in portion]
            if len(groups) != size or len(set(groups)) != size:
                raise ValueError(f"Incomplete training manifest for {author}")
    sources = {
        "liu": artifacts / LIU_CHECKOUT,
        "wang": artifacts / "article_sources/wang_pinn4soh_full",
        "pgkan": pgkan,
    }
    for name, source in sources.items():
        by_device = devices.get(name, {author_device: []})
        for hardware, groups in by_device.items():
            key = f"{name}_{hardware}" if len(by_device) > 1 else name
            jobs[key] = ["benchmarks.train_author_soh", "--author", name, "--source", source,
                         "--seed", 42, "--device", hardware, "--output", output / "originals"]
            if groups:
                jobs[key] += ["--groups", *groups]
            if name == "pgkan":
                jobs[key] += ["--data-checkout", artifacts / LIU_CHECKOUT]
    return jobs


def commands(workspace, output, device, pgkan, author_device="release", include_author_training=True):
    """Return stage commands in dependency order."""
    artifacts = workspace / "artifacts"
    sources = artifacts / "article_sources"
    peng = sources / "peng_srl_soh"
    wang = sources / "wang_pinn4soh_full"
    kan = artifacts / LIU_SNAPSHOT
    if not kan.is_dir():
        kan = artifacts / LIU_CHECKOUT
    checkpoint = sources / "tabpfn_v3" / TABPFN_V3_CHECKPOINT
    yohannes = artifacts / YOHANNES_CHECKOUT
    chemistry = output / "yohannes"
    published = output / "published"
    arch, suite, ypub = (published / key for key in ("architecture_search", "full_suite", "yohannes_chemistries"))
    data = ["--author", peng, "--data", wang / "data"]
    jobs = {
        "peng_original_ml": ["benchmarks.peng_original_ml", *data, "--output", suite],
        "peng": ["benchmarks.peng_tuned", *data, "--kan-source", kan, "--checkpoint", checkpoint,
                 "--device", device, "--output", output / "peng"],
        "stack": ["benchmarks.peng_cell_stack", "--run", output / "peng", "--output", suite],
        **{f"tabm_{phase}": ["benchmarks.peng_tabm", phase, *data, "--base", output / "peng",
                             "--output", output / "tabm", "--report", published / "peng_tabm"]
           for phase in ("oof", "fit", "freeze", "test", "report")},
        "matched": ["benchmarks.search", "--workspace", workspace, "--mode", "all", "--blend", "--features", "history",
                    "--seeds", 42, "--epochs", 18, "--device", device, "--output", output / "matched"],
        "yohannes": ["soh.yohannes.all_chemistries", "--author", yohannes, "--out", chemistry / "tables",
                     "--artifacts", chemistry / "predictions"],
        "after_charge": ["soh.yohannes.all_chemistries", "--author", yohannes, "--after-charge-only",
                         "--out", chemistry / "tables", "--artifacts", chemistry / "predictions"],
        "checkpoints": ["soh.yohannes.verify_chemistry_checkpoints", "--author", yohannes,
                        "--out", ypub / "checkpoints.csv", "--artifacts", chemistry / "predictions"],
        "pi_ekan": ["soh.yohannes.refit_chemistry_checkpoints", "--author", yohannes, "--artifacts", output / "pi_ekan",
                    "--out", ypub / "author_refit.csv", "--seed", 43, "--device", "cpu"],
        "hybrid_inputs": ["soh.yohannes.refit_blend", "--prepare", "--author", yohannes, "--source", chemistry],
        "hybrid": ["soh.yohannes.refit_blend", "--author", yohannes, "--source", chemistry,
                   "--refit", output / "pi_ekan", "--out", ypub / "refit_blend.csv"],
        "chemistry_report": ["soh.yohannes.chemistry_summary", "--source", chemistry, "--out", ypub],
        "hnei_archive": ["soh.yohannes.hnei_window_audit", "--author", yohannes,
                         "--work", output / "hnei_matched", "--out", ypub],
        "refit": ["benchmarks.refit", "--workspace", workspace, "--device", device, "--output", output / "refit"],
    }
    if include_author_training:
        jobs.update(author_commands(artifacts, output, pgkan, author_device))
    jobs.update({
        "scaler": ["benchmarks.compare_modes", "--workspace", workspace, "--output", output / "scaler"],
        "causal": ["benchmarks.peng_causal", *data, "--output", output / "causal"],
        "penalty": ["benchmarks.peng_causal", *data, "--physics-ablation", "--output", output / "penalty"],
        "original_blend": ["benchmarks.peng_pipeline", *data, "--kan-source", kan,
                           "--device", device, "--output", output / "original_blend"],
        "three_views": ["benchmarks.peng_tabpfn_views", *data, "--checkpoint", checkpoint,
                        "--device", device, "--output", output / "three_views"],
        "baselines": ["benchmarks.compare_peng_online", "--original", output / "original_blend",
                      "--causal", output / "causal", "--tabpfn", output / "three_views", "--output", arch],
        "tabm_intervals": ["benchmarks.peng_cell_stack", "--run", output / "peng", "--compare-tabm", output / "tabm",
                           "--previous", output / "causal", "--output", suite],
        "comparison": ["benchmarks.report_peng_tuned", *data, "--run", output / "peng", "--previous", output / "causal",
                       "--comparisons", arch / "peng_online_comparison.csv", "--output", arch],
        "paper_winners": ["benchmarks.peng_original_ml", "--output", suite, "--views", output / "three_views/by_seed.csv",
                          "--tuned", arch / "peng_tuned_comparison.csv", "--tabm", published / "peng_tabm/summary.csv"],
        "matched_report": ["benchmarks.report_matched_modes", "--run", output / "matched",
                           "--liu", output / "refit/liu_test_predictions.csv", "--output", suite],
        "author_report": ["benchmarks.report_author_refits", "--runs", output / "originals", "--refit", output / "refit",
                          "--output", output / "published/author_refit"],
        "pgkan_online_fit": ["benchmarks.pgkan_online", "fit", "--source", artifacts / LIU_CHECKOUT,
                             "--originals", output / "originals", "--run", output / "pgkan_online", "--device", "cpu"],
        "pgkan_online_report": ["benchmarks.pgkan_online", "report", "--originals", output / "originals",
                                "--run", output / "pgkan_online", "--shared-run", output / "matched",
                                "--output", published / "author_refit/pgkan_online.csv"],
        "wang_archive": ["benchmarks.wang_archive", "--source", wang, "--refit", output / "refit",
                         "--output", published / "author_refit"],
        "online_authors": ["benchmarks.compare_online_authors", "--liu", output / "originals/liu",
                           "--wang", output / "originals/wang", "--pgkan", output / "originals/pgkan",
                           "--peng", output / "peng", "--tabm", output / "tabm", "--output", suite / "online_authors.csv"],
        "peng_neural": ["benchmarks.peng_online_neural_blends", "--sources", sources, "--reference", output / "peng",
                        "--tabm", output / "tabm", "--output", output / "peng_neural", "--device", device],
        "peng_physics": ["benchmarks.peng_refinement", "--physics", "--artifacts", artifacts,
                         "--run-dir", output, "--output", published / "peng_physics_final"],
        "peng_damage_filter": ["benchmarks.peng_damage_filter", "--artifacts", artifacts, "--run-dir", output,
                               "--anchors", published / "peng_physics_final", "--output", published / "peng_damage_filter"],
        **{f"peng_{model}": ["benchmarks.peng_candidates", "--artifacts", artifacts,
                             "--run-dir", output, "--model", model,
                             "--output", published / "peng_candidates" / model]
           for model in ("pls_linear_tree", "pls_matern", "svr_raw", "svr_first", "svr_median5")},
        "peng_candidate_freeze": ["benchmarks.peng_candidate_report", "freeze", published / "peng_candidates"],
        "peng_candidate_report": ["benchmarks.peng_candidate_report", "report", published / "peng_candidates"],
        "peng_followup_neural": ["benchmarks.peng_followup_neural_blends", "--sources", sources, "--reference", output / "peng",
                                 "--tabm", output / "tabm", "--run", output / "peng_neural", "--output", output / "followup_neural"],
        "pgkan_neural": ["benchmarks.pgkan_neural_blends", "--source", artifacts / LIU_CHECKOUT, "--baseline", output / "pgkan_online",
                         "--shared", output / "matched", "--originals", output / "originals", "--output", output / "pgkan_neural", "--device", device],
        "matched_neural": ["benchmarks.pgkan_neural_blends", "--source",artifacts / LIU_CHECKOUT,"--shared",output / "matched",
                           "--liu-checkpoint",output / "refit/liu_test_predictions.csv","--output",output / "matched_neural","--device",device],
        "yohannes_neural": ["benchmarks.yohannes_online_neural_blends", "--sources", sources, "--reference", chemistry,
                            "--refit", output / "pi_ekan", "--reference-metrics", ypub/"refit_blend.csv",
                            "--output", output / "yohannes_neural", "--device", device],
        "neural_comparison": ["benchmarks.report_online_neural_blends", "--peng", output / "peng_neural", "--pgkan", output / "pgkan_neural",
                              "--yohannes", output / "yohannes_neural", "--followup", output / "followup_neural", "--originals",output / "originals",
                              "--reference",output / "peng","--matched",output / "matched_neural","--liu-checkpoint",output / "refit/liu_test_predictions.csv",
                              "--published",published,"--output",published / "online_neural_blends"],
        "controls": ["benchmarks.verify_controls", "--scaler", output / "scaler", "--original", output / "original_blend",
                     "--causal", output / "causal", "--penalty", output / "penalty", "--views", output / "three_views",
                     "--liu", output / "refit", "--yohannes", output / "refit", "--output", suite / "controls.csv"],
        "plots": ["benchmarks.plot_full_run", "--results", published, "--figures", output / "Figures"],
        "author_plots": ["benchmarks.plot_full_run", "--authors-only", "--results", published, "--figures", output / "Figures"],
        "supervisor": ["results_analysis_code.supervisor_report", "--results", PROCESSED_RESULTS,
                       "--xjtu-reference", PROJECT_ROOT, "--run-comparisons", published / "online_neural_blends/comparisons.csv",
                       "--output", output / SUPERVISOR_REPORT_NAME],
    })
    return jobs
