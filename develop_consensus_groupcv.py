"""Explore consensus improvements with nested oxide-group CV and honest plots."""
from __future__ import annotations

import hashlib
import json
import platform
import re
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v6_dd_revision_dft" / "consensus_development_20261130"
SEED = 20261130
TARGETS = ("CO2", "H2O", "selectivity")
SINGLE_KEYS = ("SevenNet", "Orb recorded", "MACE fixed", "MACE recorded", "UMA fixed", "UMA recorded")
ORIGINAL = "Original consensus"
REVISED = "Nested weighted consensus"
SELECTOR = "Nested single-model selector"
REGULARIZATIONS = (0.0, 1.0, 5.0, 15.0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def expanded(values):
    """Predicted selectivity always equals predicted CO2 minus predicted H2O."""
    return np.column_stack((values[:, 0], values[:, 1], values[:, 0] - values[:, 1]))


def joint_error(prediction, reference):
    return np.abs(prediction - reference).mean(axis=1)


def fit_l1(x, y, regularization=0.0, offsets=False, affine=False):
    """Convex shared-weight, paired-species L1 fit solved by linear programming."""
    n, m, gases = x.shape
    assert gases == 2 and y.shape == (n, 3)
    if affine:
        assert m == 1 and offsets
    if m == 1 and not offsets and not affine:
        return {"weights": [1.0], "offsets": [0.0, 0.0]}
    nb = 2 if offsets else 0
    # Coefficient design is CO2 block, H2O block, then energy-difference block.
    design = np.vstack((x[:, :, 0], x[:, :, 1], x[:, :, 0] - x[:, :, 1]))
    if offsets:
        bdesign = np.column_stack((np.r_[np.ones(n), np.zeros(n), np.ones(n)],
                                   np.r_[np.zeros(n), np.ones(n), -np.ones(n)]))
        design = np.column_stack((design, bdesign))
    response = np.r_[y[:, 0], y[:, 1], y[:, 2]]
    p = m + nb
    t0 = p
    u0 = t0 + 3 * n
    v0 = u0 + m
    size = v0 + nb
    cost = np.zeros(size)
    cost[t0:u0] = 1.0 / (3 * n)
    cost[u0:v0] = regularization
    cost[v0:] = 0.05
    upper = np.zeros((6 * n + 2 * m + 2 * nb, size))
    bounds_y = np.zeros(len(upper))
    upper[:3*n, :p] = design
    upper[:3*n, t0:u0] = -np.eye(3*n)
    bounds_y[:3*n] = response
    upper[3*n:6*n, :p] = -design
    upper[3*n:6*n, t0:u0] = -np.eye(3*n)
    bounds_y[3*n:6*n] = -response
    for j in range(m):
        a = 6*n + 2*j
        upper[a, j] = 1; upper[a, u0+j] = -1
        upper[a+1, j] = -1; upper[a+1, u0+j] = -1
        bounds_y[a] = 1/m; bounds_y[a+1] = -1/m
    for j in range(nb):
        a = 6*n + 2*m + 2*j
        upper[a, m+j] = 1; upper[a, v0+j] = -1
        upper[a+1, m+j] = -1; upper[a+1, v0+j] = -1
    bounds = ([(0, 2)] if affine else [(0, 1)] * m)
    bounds += [(-60, 60)] * nb + [(0, None)] * (3*n + m + nb)
    eq = None if affine else np.r_[np.ones(m), np.zeros(size-m)][None, :]
    result = linprog(cost, A_ub=upper, b_ub=bounds_y,
                     A_eq=eq, b_eq=None if affine else [1.0],
                     bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x[:m]
    bias = result.x[m:m+nb] if offsets else np.zeros(2)
    assert np.all(weights >= -1e-7)
    if not affine:
        assert np.isclose(weights.sum(), 1.0, atol=1e-7)
    return {"weights": weights.tolist(), "offsets": bias.tolist()}


def predict(x, fitted):
    return expanded(np.einsum("nmg,m->ng", x, np.array(fitted["weights"]))
                    + np.array(fitted["offsets"]))


def load_data():
    sources = [ROOT / "v6_top50_for_vasp_dft.csv", ROOT / "v6_top50_stage4_live_results.csv"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    frame = pd.read_csv(sources[0]).merge(pd.read_csv(sources[1]), on=["Rank", "System_ID"],
                                         validate="one_to_one").sort_values("Rank").reset_index(drop=True)
    assert len(frame) == 50 and frame.Rank.tolist() == list(range(1, 51))
    frame["oxide_group"] = frame.Slab_ID.map(lambda s: re.match(r"^[A-Za-z0-9]+", s).group())
    cov = frame.Win_CO2_Channel.eq("Covalent_Product")
    values = {
        "SevenNet": (frame.dE_CO2_7Net_i12_odac23_kJ, frame.dE_H2O_7Net_i12_odac23_kJ),
        "Orb recorded": (frame.dE_CO2_Orb_v3_D3_kJ, frame.dE_H2O_Orb_v3_noD3_kJ),
        "MACE fixed": (frame.dE_CO2_MH1_r2scan_kJ, frame.dE_H2O_MH1_r2scan_kJ),
        "MACE recorded": (np.where(cov, frame.dE_CO2_MH1_omol_kJ, frame.dE_CO2_MH1_r2scan_kJ), frame.dE_H2O_MH1_r2scan_kJ),
        "UMA fixed": (frame.dE_CO2_UMA_omat_kJ, frame.dE_H2O_UMA_omat_kJ),
        "UMA recorded": (np.where(cov, frame.dE_CO2_UMA_omol_kJ, frame.dE_CO2_UMA_omat_kJ), frame.dE_H2O_UMA_omat_kJ),
    }
    singles = {k: np.column_stack(v)[:, None, :] for k, v in values.items()}
    policies = {p: np.concatenate([singles[k] for k in keys], axis=1) for p, keys in {
        "fixed": ("SevenNet", "Orb recorded", "MACE fixed", "UMA fixed"),
        "recorded": ("SevenNet", "Orb recorded", "MACE recorded", "UMA recorded")}.items()}
    original = expanded(frame[["dE_CO2_SuperCons4_kJ", "dE_H2O_SuperCons4_kJ"]].to_numpy())
    assert np.allclose(expanded(policies["recorded"].mean(axis=1)), original, atol=0.011)
    y = frame[["dE_CO2_Stage4_kJ", "dE_H2O_Stage4_kJ", "ddE_Selectivity_Stage4_kJ"]].to_numpy()
    assert np.allclose(y[:, 0] - y[:, 1], y[:, 2], atol=0.011)
    assert np.isfinite(y).all()
    for x in [*singles.values(), *policies.values()]:
        assert np.isfinite(x).all()
    return frame, singles, policies, original, y, hashes


def evaluate(frame, singles, policies, original, y, cohort, group_col="oxide_group", output_dir=None):
    output_dir = OUT if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = frame[group_col].astype(str).to_numpy()
    unique_groups = sorted(set(groups))
    configurations = [(p, lam, bias) for p in ("fixed", "recorded")
                      for bias in (False, True) for lam in REGULARIZATIONS]
    predictions = {"Raw " + k: expanded(v[:, 0, :]) for k, v in singles.items()}
    predictions[ORIGINAL] = original.copy()
    for key in [REVISED, SELECTOR, *("Calibrated " + k for k in SINGLE_KEYS)]:
        predictions[key] = np.full_like(y, np.nan)
    audit = []
    assigned = np.zeros(len(frame), dtype=int)

    @lru_cache(maxsize=None)
    def fit_cached(train_tuple, family, key, lam=0.0, calibration="raw"):
        train = np.array(train_tuple, dtype=int)
        if family == "ensemble":
            x = policies[key][train]
            return fit_l1(x, y[train], lam, offsets=calibration == "offset")
        return fit_l1(singles[key][train], y[train], offsets=calibration != "raw",
                      affine=calibration == "affine")

    for held_out in unique_groups:
        train = np.flatnonzero(groups != held_out)
        test = np.flatnonzero(groups == held_out)
        assert not set(groups[train]) & set(groups[test])
        assigned[test] += 1
        inner = [(train[groups[train] != g], train[groups[train] == g])
                 for g in sorted(set(groups[train]))]
        ensemble_scores = []
        for policy, lam, bias in configurations:
            errors = []
            for inner_train, valid in inner:
                assert not set(groups[inner_train]) & set(groups[valid])
                fitted = fit_cached(tuple(inner_train), "ensemble", policy, lam,
                                    "offset" if bias else "raw")
                errors.extend(joint_error(predict(policies[policy][valid], fitted), y[valid]))
            ensemble_scores.append({"policy": policy, "regularization": lam,
                                    "offsets": bias, "inner_joint_MAE": float(np.mean(errors))})
        best = min(ensemble_scores, key=lambda z: (round(z["inner_joint_MAE"], 9), z["offsets"],
                                                  -z["regularization"], z["policy"] != "fixed"))
        fitted = fit_cached(tuple(train), "ensemble", best["policy"], best["regularization"],
                            "offset" if best["offsets"] else "raw")
        predictions[REVISED][test] = predict(policies[best["policy"]][test], fitted)
        single_choices = []
        for key in SINGLE_KEYS:
            options = []
            for mode in ("raw", "offset", "affine"):
                errors = []
                for inner_train, valid in inner:
                    f = fit_cached(tuple(inner_train), "single", key, 0.0, mode)
                    errors.extend(joint_error(predict(singles[key][valid], f), y[valid]))
                options.append({"model": key, "calibration": mode,
                                "inner_joint_MAE": float(np.mean(errors))})
            choice = min(options, key=lambda z: (round(z["inner_joint_MAE"], 9),
                                                  ("raw", "offset", "affine").index(z["calibration"])))
            f = fit_cached(tuple(train), "single", key, 0.0, choice["calibration"])
            predictions["Calibrated " + key][test] = predict(singles[key][test], f)
            single_choices.append({**choice, "fit": f, "calibration_candidates": options})
        selected = min(single_choices, key=lambda z: (round(z["inner_joint_MAE"], 9),
                                                       SINGLE_KEYS.index(z["model"])))
        predictions[SELECTOR][test] = predictions["Calibrated " + selected["model"]][test]
        audit.append({"held_out_group": held_out, "group_column": group_col,
                      **({"held_out_oxide": held_out} if group_col == "oxide_group" else {}),
                      "train_ranks": frame.iloc[train].Rank.tolist(),
                      "test_ranks": frame.iloc[test].Rank.tolist(), "ensemble_choice": best,
                      "ensemble_fit": fitted, "inner_ensemble_candidates": ensemble_scores,
                      "single_choices": single_choices,
                      "selected_single_model": selected["model"],
                      "selected_single_calibration": selected["calibration"]})
        print(json.dumps({"cohort": cohort, "completed_outer_fold": held_out,
                          "n_test": len(test), "selected_policy": best["policy"]}), flush=True)
    assert np.all(assigned == 1)
    assert all(np.isfinite(v).all() for v in predictions.values())
    assert all(np.allclose(v[:, 0] - v[:, 1], v[:, 2]) for v in predictions.values())
    dump(output_dir / f"{cohort}_fold_audit.json", audit)
    metrics = []
    for method, prediction in predictions.items():
        errors = np.abs(prediction - y)
        for j, target in enumerate((*TARGETS, "joint")):
            e = errors.mean(axis=1) if target == "joint" else errors[:, j]
            oxides = frame.oxide_group.astype(str).to_numpy()
            row = {"cohort": cohort, "method": method, "target": target, "n": len(frame),
                   "oxide_groups": len(set(oxides)), "MAE_kJ_mol": float(e.mean()),
                   "equal_oxide_MAE_kJ_mol": float(np.mean([e[oxides == g].mean() for g in sorted(set(oxides))])),
                   "validation_group_column": group_col, "validation_group_count": len(unique_groups),
                   "equal_validation_group_MAE_kJ_mol": float(np.mean([e[groups == g].mean() for g in unique_groups]))}
            if target != "joint":
                diff = prediction[:, j] - y[:, j]
                row.update(RMSE_kJ_mol=float(np.sqrt(np.mean(diff**2))), bias_kJ_mol=float(diff.mean()),
                           Spearman=float(spearmanr(prediction[:, j], y[:, j]).statistic),
                           within_10_fraction=float(np.mean(e <= 10)))
            metrics.append(row)
    pd.DataFrame(metrics).to_csv(output_dir / f"{cohort}_metrics.csv", index=False)
    rows = []
    for method, prediction in predictions.items():
        for i in range(len(frame)):
            row = {"Rank": int(frame.iloc[i].Rank), "System_ID": frame.iloc[i].System_ID,
                   "oxide_group": str(frame.iloc[i].oxide_group), "method": method,
                   "validation_group": groups[i], "validation_group_column": group_col}
            for j, target in enumerate(TARGETS):
                row[f"DFT_{target}"] = y[i, j]
                row[f"prediction_{target}"] = prediction[i, j]
                row[f"error_{target}"] = prediction[i, j] - y[i, j]
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / f"{cohort}_predictions.csv", index=False)
    # Fixed OOF paired cluster bootstrap: descriptive, not a refitted CI.
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(unique_groups), np.repeat(1 / len(unique_groups), len(unique_groups)), size=20000)
    sizes = np.array([(groups == g).sum() for g in unique_groups])
    denominator = draws @ sizes
    comparisons = []
    for key, prediction in predictions.items():
        if key == REVISED:
            continue
        for target_index, target in enumerate((*TARGETS, "joint")):
            errors_new = np.abs(predictions[REVISED] - y)
            errors_old = np.abs(prediction - y)
            diff = (errors_old - errors_new).mean(axis=1) if target == "joint" else (errors_old-errors_new)[:, target_index]
            sums = np.array([diff[groups == g].sum() for g in unique_groups])
            samples = (draws @ sums) / denominator
            lo, hi = np.quantile(samples, [.025, .975])
            comparisons.append({"cohort": cohort, "baseline": key, "target": target,
                                "MAE_reduction_kJ_mol": float(diff.mean()),
                                "descriptive_group_bootstrap95_low": float(lo),
                                "descriptive_group_bootstrap95_high": float(hi)})
    pd.DataFrame(comparisons).to_csv(output_dir / f"{cohort}_paired_comparisons.csv", index=False)
    return pd.DataFrame(metrics), pd.DataFrame(comparisons), predictions, audit


def plot_results(metrics, comparisons):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    raw = ["Raw " + k for k in SINGLE_KEYS] + [ORIGINAL, SELECTOR, REVISED]
    fair = ["Calibrated " + k for k in SINGLE_KEYS] + [SELECTOR, REVISED]
    labels = {"Raw " + k: k + " (raw)" for k in SINGLE_KEYS}
    labels.update({"Calibrated " + k: k + " (nested calibration)" for k in SINGLE_KEYS})
    labels.update({ORIGINAL: "Original four-model consensus", SELECTOR: "Single-model selector (nested CV)",
                   REVISED: "Developed consensus (nested CV)"})
    def color(method):
        return "#087F8C" if method == REVISED else "#D17A22" if method == SELECTOR else "#576B86" if method == ORIGINAL else "#B1BAC6"
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4), gridspec_kw={"hspace": .48, "wspace": .60})
    joint = metrics[metrics.target.eq("joint")].set_index("method").MAE_kJ_mol
    for ax, methods, title, tag in [(axes[0, 0], raw, "Raw models and developed consensus", "A"),
                                     (axes[0, 1], fair, "Fair comparison: single models can calibrate", "B")]:
        values = joint.loc[methods].to_numpy()
        ax.barh(np.arange(len(methods)), values, color=[color(k) for k in methods], height=.67)
        ax.set_yticks(np.arange(len(methods)), [labels[k] for k in methods], fontsize=9)
        ax.invert_yaxis(); ax.set_xlim(0, max(values)*1.18)
        for i, value in enumerate(values): ax.text(value+.25, i, f"{value:.2f}", va="center", fontsize=9)
        ax.set_xlabel("Joint MAE (kJ/mol; lower is better)")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=14)
        ax.text(-.11, 1.08, tag, transform=ax.transAxes, fontweight="bold", fontsize=14)
        ax.xaxis.grid(True, color="#E6E9ED", linewidth=.6); ax.set_axisbelow(True)
    ax = axes[1, 0]
    x = np.arange(3); width=.24
    for i, method in enumerate((ORIGINAL, SELECTOR, REVISED)):
        values = metrics[metrics.method.eq(method)].set_index("target").loc[list(TARGETS), "MAE_kJ_mol"].to_numpy()
        ax.bar(x+(i-1)*width, values, width=width, color=color(method), label=labels[method])
        for xx, value in zip(x+(i-1)*width, values): ax.text(xx, value+.25, f"{value:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["CO2 adsorption", "H2O adsorption", "CO2 - H2O"])
    ax.set_ylabel("MAE (kJ/mol; lower is better)"); ax.set_ylim(bottom=0)
    ax.set_title("All component errors remain visible", loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.text(-.11, 1.08, "C", transform=ax.transAxes, fontweight="bold", fontsize=14)
    ax.yaxis.grid(True, color="#E6E9ED", linewidth=.6); ax.set_axisbelow(True)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, .055),
               frameon=False, fontsize=9, ncol=3)
    ax = axes[1, 1]
    selection = comparisons[comparisons.target.eq("joint")].set_index("baseline").loc[fair[:-1]]
    for i, (method, row) in enumerate(selection.iterrows()):
        point=row.MAE_reduction_kJ_mol; lo=row.descriptive_group_bootstrap95_low; hi=row.descriptive_group_bootstrap95_high
        ax.plot([lo, hi], [i, i], color="#6D7885", linewidth=1.5)
        ax.scatter(point, i, color="#087F8C", s=28, zorder=3)
    ax.axvline(0, color="#B44B4B", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(selection)), [labels[k].replace(" (nested calibration)", "") for k in selection.index], fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("Baseline MAE - developed-consensus MAE (kJ/mol)\nPositive values favor consensus")
    ax.set_title("Paired differences with descriptive 95% intervals", loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.text(-.11, 1.08, "D", transform=ax.transAxes, fontweight="bold", fontsize=14)
    ax.xaxis.grid(True, color="#E6E9ED", linewidth=.6); ax.set_axisbelow(True)
    fig.suptitle("Exploratory consensus development against existing DFT references", fontsize=16, fontweight="bold", y=.98)
    fig.text(.5, .938, "50 selected candidates | nested leave-one-oxide-composition-out evaluation | joint score averages three related energy targets", ha="center", fontsize=10)
    fig.text(.5, .025, "Fitted predictions exclude each test oxide from all fitting and tuning. Prior cohort selection remains a limitation.\nIntervals resample fixed outer-fold errors by oxide; they are descriptive and do not refit the procedure.", ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(left=.19, right=.98, top=.87, bottom=.14)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"consensus_validation.{extension}", dpi=240, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "PROTOCOL.md").exists():
        raise RuntimeError("Write the analysis protocol before running fits.")
    frame, singles, policies, original, y, hashes = load_data()
    results = {}
    for cohort, mask in (("all50", np.ones(len(frame), dtype=bool)),
                         ("protocol47", ~frame.Rank.isin([20, 37, 46]).to_numpy())):
        f = frame.loc[mask].reset_index(drop=True)
        result = evaluate(f, {k:v[mask] for k,v in singles.items()},
                          {k:v[mask] for k,v in policies.items()}, original[mask], y[mask], cohort)
        results[cohort] = result
    metrics, comparisons, predictions, audit = results["all50"]
    archived = pd.read_csv(ROOT / "v6_dd_revision_dft/followup_12h_20261129/analysis/mlip_metrics_all_subsets_heads.csv")
    for target in TARGETS:
        ref = archived[(archived["subset"] == "all50") & (archived.model == "Four-model recorded consensus") & (archived.target == target)].iloc[0]
        observed = metrics[(metrics.method == ORIGINAL) & (metrics.target == target)].iloc[0]
        assert np.isclose(ref.MAE_kJ_mol, observed.MAE_kJ_mol)
        assert np.isclose(ref.RMSE_kJ_mol, observed.RMSE_kJ_mol)
    plot_results(metrics, comparisons)
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": hashes,
               "protocol_sha256": digest(OUT / "PROTOCOL.md"), "script_sha256": digest(Path(__file__)),
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
               "outer_groups": frame.oxide_group.value_counts().to_dict(),
               "qualification": "Exploratory retrospective nested CV on the selected cohort; no new DFT and no external holdout.",
               "cohorts": {}}
    for cohort, (table, paired, _, _) in results.items():
        joint = table[table.target.eq("joint")].set_index("method").MAE_kJ_mol
        raw = joint.loc[["Raw " + k for k in SINGLE_KEYS]]
        calibrated = joint.loc[["Calibrated " + k for k in SINGLE_KEYS]]
        reduction = paired[(paired.baseline == SELECTOR) & (paired.target == "joint")].iloc[0]
        summary["cohorts"][cohort] = {"joint_MAE": joint.to_dict(),
            "best_observed_raw_single": raw.idxmin(), "best_observed_calibrated_single": calibrated.idxmin(),
            "improvement_over_nested_single_selector": reduction.to_dict(),
            "beats_every_raw_single_point_estimate": bool(joint[REVISED] < raw.min()),
            "beats_every_calibrated_single_point_estimate": bool(joint[REVISED] < calibrated.min())}
    for rel, before in hashes.items():
        assert digest(ROOT / rel) == before, "Canonical input changed during analysis"
    summary["verification"] = {"source_hashes_unchanged": True, "all_cases_held_out_once": True,
                                "oxide_train_test_disjoint": True, "raw_metrics_match_archive": True,
                                "all_predictions_and_weight_constraints_checked": True}
    dump(OUT / "summary.json", summary)
    main_scores = metrics.pivot(index="method", columns="target", values="MAE_kJ_mol")
    lines = ["# Exploratory consensus development", "", summary["qualification"], "",
             "The primary score is the arithmetic mean of CO2, H2O and selectivity MAEs. All are in kJ/mol.", "",
             "| Method | CO2 MAE | H2O MAE | Selectivity MAE | Joint MAE |",
             "|---|---:|---:|---:|---:|"]
    for method, row in main_scores.iterrows():
        lines.append(f"| {method} | {row.CO2:.3f} | {row.H2O:.3f} | {row.selectivity:.3f} | {row.joint:.3f} |")
    lines.extend(["", "## Scope and interpretation", "",
        "The original consensus and canonical DFT references remain unchanged. The developed predictor is fitted to DFT in training folds and must be described as a new, supervised calibration/stacking method.",
        "Single-model competitors receive nested selection of raw, offset, or bounded affine calibration. The single-model selector also chooses model identity within each outer training set.",
        "Nested tuning prevents direct use of an outer test oxide during fitting. It cannot undo the earlier selection and inspection of the 50 candidates or prove whole-library recall.",
        "Both all50 and protocol47 results are retained. Protocol47 excludes the already documented R20/R37/R46 exceptions; it is not an independent validation sample.",
        "Paired oxide-bootstrap intervals condition on fixed outer predictions. With few oxide groups, overlapping training sets and prior cohort use, these are descriptive rather than confirmatory significance evidence.",
        "Do not claim that the developed consensus is better on every target or family unless the exported results actually show that. Do not relabel the revised predictions as original screening predictions.", "",
        "Figures: consensus_validation.png, consensus_validation.pdf, consensus_validation.svg.",
        "Reproduce: python develop_consensus_groupcv.py", ""])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
