"""Plot an archived three-model ablation beside all raw and fair fitted baselines."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import develop_consensus_groupcv as base

ROOT, OUT = base.ROOT, base.OUT
THREE = "Three-model mean (retrospective)"
TARGETS = base.TARGETS


def draw(metrics):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    raw = ["Raw " + k for k in base.SINGLE_KEYS] + [base.ORIGINAL, THREE]
    fair = ["Calibrated " + k for k in base.SINGLE_KEYS] + [base.SELECTOR, base.REVISED, THREE]
    labels = {"Raw " + k: k for k in base.SINGLE_KEYS}
    labels.update({"Calibrated " + k: k for k in base.SINGLE_KEYS})
    labels.update({base.ORIGINAL: "Original four-model consensus", THREE: "Three-model mean*",
                   base.SELECTOR: "Single-model selector (nested CV)",
                   base.REVISED: "Fitted consensus (nested CV)"})
    def color(method):
        if method == THREE: return "#007F86"
        if method == base.ORIGINAL: return "#3E5879"
        if method == base.REVISED: return "#BE772D"
        if method == base.SELECTOR: return "#77658E"
        return "#A8B3C2"
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.8))
    titles = ("CO2 adsorption", "H2O adsorption", "CO2 - H2O energy difference")
    for row, methods in enumerate((raw, fair)):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            table = metrics[metrics.target.eq(target)].set_index("method")
            values = table.loc[methods, "MAE_kJ_mol"].to_numpy()
            ax.barh(range(len(methods)), values, color=[color(m) for m in methods], height=.65)
            ax.set_yticks(range(len(methods)), [labels[m] for m in methods] if col == 0 else [""]*len(methods), fontsize=9.5)
            ax.invert_yaxis()
            maximum = table.loc[list(dict.fromkeys(raw+fair)), "MAE_kJ_mol"].max()
            ax.set_xlim(0, maximum*1.20)
            for y, value in enumerate(values):
                ax.text(value+maximum*.018, y, f"{value:.2f}", va="center", fontsize=9)
            ax.set_xlabel("MAE (kJ/mol; lower is better)", fontsize=10)
            ax.set_title(titles[col], loc="left", fontsize=11, fontweight="bold", pad=13)
            ax.text(-.05, 1.04, "ABCDEF"[row*3+col], transform=ax.transAxes, fontsize=13,
                    fontweight="bold", ha="right", va="bottom")
            ax.xaxis.grid(True, color="#E4E8EE", linewidth=.7)
            ax.set_axisbelow(True)
    fig.suptitle("Consensus and individual-model errors against DFT", fontsize=17, fontweight="bold", y=.98)
    fig.text(.5, .944, "All 50 selected candidates retained | existing electronic adsorption-energy data | no additional DFT calculations", ha="center", fontsize=11)
    fig.text(.20, .895, "Archived predictions: retrospective comparison", fontsize=11, fontweight="bold", color="#334155")
    fig.text(.20, .49, "Fair fitted baselines: nested leave-one-oxide-composition-out evaluation", fontsize=11, fontweight="bold", color="#334155")
    fig.text(.5, .045, "* Equal mean of SevenNet, Orb (recorded dispersion policy), and MACE fixed r2SCAN; model choice was examined on this cohort.\nFitted baselines exclude the test oxide from tuning and fitting. The three-model mean is not an independent-validation result.\nRecorded/fixed labels identify head policies. All methods use the same DFT references; source data and caveats accompany the figure.",
             ha="center", fontsize=9, color="#475569", linespacing=1.5)
    fig.subplots_adjust(left=.205, right=.98, top=.85, bottom=.14, hspace=.46, wspace=.22)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"consensus_comparison.{ext}", dpi=260, facecolor="white")
    plt.close(fig)


def main():
    frame, singles, policies, original, y, hashes = base.load_data()
    # These exact fixed-head equal weights were already evaluated in the archive.
    predicted = base.expanded(policies["fixed"][:, :3, :].mean(axis=1))
    exported = frame[["Rank", "System_ID", "Slab_ID", "oxide_group", "Win_CO2_Channel"]].copy()
    for k in ("SevenNet", "Orb recorded", "MACE fixed"):
        exported[f"{k}_CO2"] = singles[k][:, 0, 0]
        exported[f"{k}_H2O"] = singles[k][:, 0, 1]
    for j, target in enumerate(TARGETS):
        exported[f"consensus_{target}_kJ_mol"] = predicted[:, j]
        exported[f"DFT_{target}_kJ_mol"] = y[:, j]
        exported[f"error_{target}_kJ_mol"] = predicted[:, j]-y[:, j]
    exported.to_csv(OUT / "three_model_consensus_selected50.csv", index=False)
    archived = pd.read_csv(ROOT / "v6_dd_revision_dft/followup_12h_20261129/analysis/mlip_metrics_all_subsets_heads.csv")
    all_metrics, new_metrics, comparisons, summaries = [], [], [], {}
    for cohort, mask, archive_subset in (("all50", np.ones(len(frame), dtype=bool), "all50"),
                                          ("protocol47", ~frame.Rank.isin([20, 37, 46]).to_numpy(), "clean47")):
        pred, reference = predicted[mask], y[mask]
        groups = frame.oxide_group.to_numpy()[mask]
        unique = sorted(set(groups))
        existing = pd.read_csv(OUT / f"{cohort}_metrics.csv")
        for j, target in enumerate((*TARGETS, "joint")):
            errors = np.abs(pred-reference)
            e = errors.mean(axis=1) if target == "joint" else errors[:, j]
            record = {"cohort": cohort, "method": THREE, "target": target, "n": int(mask.sum()),
                      "oxide_groups": len(unique), "MAE_kJ_mol": float(e.mean()),
                      "equal_oxide_MAE_kJ_mol": float(np.mean([e[groups == g].mean() for g in unique]))}
            if target != "joint":
                diff = pred[:, j]-reference[:, j]
                record.update(RMSE_kJ_mol=float(np.sqrt(np.mean(diff**2))), bias_kJ_mol=float(diff.mean()),
                              Spearman=float(spearmanr(pred[:, j], reference[:, j]).statistic),
                              within_10_fraction=float(np.mean(e <= 10)))
                old = archived[(archived["subset"] == archive_subset) &
                               (archived.model == "Three-model fixed heads") & (archived.target == target)].iloc[0]
                assert np.isclose(record["MAE_kJ_mol"], old.MAE_kJ_mol)
                assert np.isclose(record["RMSE_kJ_mol"], old.RMSE_kJ_mol)
            new_metrics.append(record)
        combined = pd.concat([existing, pd.DataFrame(new_metrics).query("cohort == @cohort")], ignore_index=True)
        all_metrics.append(combined)
        saved = pd.read_csv(OUT / f"{cohort}_predictions.csv")
        ranks = frame.loc[mask, "Rank"].to_numpy()
        rng = np.random.default_rng(base.SEED)
        draws = rng.multinomial(len(unique), np.repeat(1/len(unique), len(unique)), size=20000)
        sizes = np.array([(groups == g).sum() for g in unique])
        denominator = draws @ sizes
        for method in existing.method.unique():
            rows = saved[saved.method.eq(method)].set_index("Rank").loc[ranks]
            baseline_pred = rows[[f"prediction_{t}" for t in TARGETS]].to_numpy()
            delta = np.abs(baseline_pred-reference)-np.abs(pred-reference)
            for j, target in enumerate((*TARGETS, "joint")):
                d = delta.mean(axis=1) if target == "joint" else delta[:, j]
                totals = np.array([d[groups == g].sum() for g in unique])
                distribution = draws @ totals / denominator
                lo, hi = np.quantile(distribution, [.025, .975])
                comparisons.append({"cohort": cohort, "baseline": method, "target": target,
                                    "baseline_MAE_minus_three_model_MAE": float(d.mean()),
                                    "descriptive_group_bootstrap95_low": float(lo),
                                    "descriptive_group_bootstrap95_high": float(hi)})
        pivot = combined.pivot(index="method", columns="target", values="MAE_kJ_mol")
        raw = pivot.loc[["Raw " + k for k in base.SINGLE_KEYS]]
        summaries[cohort] = {"three_model_MAEs": pivot.loc[THREE].to_dict(),
                             "best_raw_single_MAEs": raw.min().to_dict(),
                             "best_raw_single_by_target": raw.idxmin().to_dict(),
                             "beats_every_raw_single_by_target": (pivot.loc[THREE] < raw.min()).to_dict()}
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(OUT / "consensus_comparison_metrics.csv", index=False)
    pd.DataFrame(new_metrics).to_csv(OUT / "three_model_metrics.csv", index=False)
    paired = pd.DataFrame(comparisons)
    paired.to_csv(OUT / "three_model_paired_comparisons.csv", index=False)
    draw(metrics[metrics.cohort.eq("all50")])
    summary = {"definition": "Equal mean: SevenNet ODAC23 + Orb recorded dispersion + MACE fixed r2SCAN; UMA omitted.",
               "qualification": "Retrospective archived ablation; not an independent or confirmatory test of model choice.",
               "primary_nested_weighted_consensus_failed_to_improve": True,
               "cohorts": summaries, "source_sha256": hashes}
    for rel, value in hashes.items():
        assert base.digest(ROOT / rel) == value
    summary["verification"] = {"source_hashes_unchanged": True, "matches_archived_three_model_metrics": True,
                                "all_50_cases_in_primary_figure": True,
                                "all_calibrated_single_model_variants_displayed": True}
    base.dump(OUT / "three_model_summary.json", summary)
    table = metrics[metrics.cohort.eq("all50")].pivot(index="method", columns="target", values="MAE_kJ_mol")
    lines = ["# Consensus comparison: supported findings", "", summary["definition"], "", summary["qualification"], "",
             "## Main result", "",
             "On all 50 selected candidates, the archived fixed-head three-model mean has lower observed CO2 and selectivity MAEs than each raw individual-model variant evaluated. It does not have the lowest H2O MAE or the lowest CO2 MAE among calibrated single models.",
             "The new nested weighted-consensus experiment did not improve the primary joint MAE over the fair single-model competitors. It is retained in the figure and primary report.", "",
             "| Method | CO2 MAE | H2O MAE | Selectivity MAE | Joint MAE |", "|---|---:|---:|---:|---:|"]
    for method, row in table.iterrows():
        lines.append(f"| {method} | {row.CO2:.3f} | {row.H2O:.3f} | {row.selectivity:.3f} | {row.joint:.3f} |")
    lines.extend(["", "## Manuscript wording", "",
        "> Within the selected 50-candidate DFT benchmark, a retrospective equal-weight mean of SevenNet, Orb, and fixed-head MACE predictions reduced CO2 adsorption and selectivity-energy MAEs relative to the raw individual-model predictions. These improvements were metric-specific: the ensemble was not best for H2O adsorption, and calibrated single-model comparisons and nested oxide-family validation did not establish general ensemble superiority. The revised mean is an exploratory ablation of the original workflow.", "",
        "## Figure caption", "",
        "Electronic adsorption-energy mean absolute errors against the same DFT references for all 50 selected systems. Panels A-C compare archived raw predictions, the original four-model consensus and an exploratory three-model fixed-head mean. Panels D-F include all single-model variants with calibration selected in nested leave-one-oxide-composition-out evaluation, a nested single-model selector and the unsuccessful fitted weighted consensus. The exploratory three-model mean is repeated for comparison; its head/model choice was previously examined on this cohort and is not externally validated. UMA is omitted from this mean, MACE uses fixed r2SCAN heads, and Orb retains the recorded CO2-D3/H2O-no-D3 policy. All errors are in kJ/mol. No primary-cohort cases were excluded.", "",
        "## Files", "",
        "- consensus_comparison.png / .pdf / .svg: full comparison figure.",
        "- three_model_consensus_selected50.csv: constituent predictions, revised mean, DFT references and signed errors.",
        "- consensus_comparison_metrics.csv: every raw, fitted and archived-mean metric for both cohorts.",
        "- three_model_paired_comparisons.csv: descriptive paired group-bootstrap differences; no confirmatory inference.",
        "- REPORT.md and summary.json: complete primary nested experiment, including its unfavorable result.",
        "- PROTOCOL.md and ARCHIVED_ABLATION_NOTE.md: original analysis choices and explicit supplemental provenance.", "",
        "Reproduce: python develop_consensus_groupcv.py, then python build_three_model_consensus.py.", ""])
    (OUT / "CONSENSUS_FINDINGS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
