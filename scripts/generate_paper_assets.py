"""Generate verified 5-dataset benchmark results and publication figures for paper & PPT."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import GridSearchCV

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ahga_engine import (
    BUILTIN_DATASETS,
    FitnessEvaluator,
    analyze_and_recommend,
    benchmark_all_models,
    build_custom_model,
    compute_feature_attribution,
    evaluate_model_metrics,
    generate_builtin_dataset,
    preprocess_dataset,
    run_ahga_sa,
    run_ga_only,
    run_sa_only,
)

OUT_DIR = PROJECT_DIR / "hasil_pembuktian_ahgasa"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#f8fafc"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["font.size"] = 10

PALETTE = ["#1D4ED8", "#059669", "#D97706", "#7C3AED", "#DC2626"]
METHOD_COLORS = {
    "GA Murni": "#D97706",
    "SA Murni": "#059669",
    "AHGA-SA (Proposed)": "#1D4ED8",
}


def run_all() -> None:
    experiments: list[dict] = []
    summary_json: list[dict] = []

    for ds_name in BUILTIN_DATASETS:
        df = generate_builtin_dataset(ds_name)
        target_col = df.columns[-1]
        diag = analyze_and_recommend(df, target_col)
        task = diag["task"]
        mname = diag["rec_model"]
        fit_metric = diag["rec_fitness"]

        prep = preprocess_dataset(df, target_col, [], task, random_state=10)
        all_idx = np.arange(len(prep["feature_names"]))
        p = len(all_idx)

        ev = FitnessEvaluator(
            prep["X_int_tr"],
            prep["y_int_tr"],
            prep["X_val"],
            prep["y_val"],
            task=task,
            model_name=mname,
            metric_name=fit_metric,
            cv_folds=3,
            parsimony_lambda=0.005,
            X_tr_full=prep["X_tr_full"],
            y_tr_full=prep["y_tr_full"],
        )

        res_base = evaluate_model_metrics(
            build_custom_model(mname, task),
            prep["X_tr_full"],
            prep["y_tr_full"],
            prep["X_test"],
            prep["y_test"],
            task,
            "1. Baseline (Semua Fitur)",
            p,
            p,
            0.0,
        )

        ga_idx, ga_ms, ga_curve = run_ga_only(
            ev, N=6, generations=4, Cr=0.70, Mr=0.20, S=2, seed=42
        )
        res_ga = evaluate_model_metrics(
            build_custom_model(mname, task),
            prep["X_tr_full"][:, ga_idx],
            prep["y_tr_full"],
            prep["X_test"][:, ga_idx],
            prep["y_test"],
            task,
            "2. GA Murni",
            p,
            len(ga_idx),
            ga_ms,
        )

        sa_idx, sa_ms, sa_curve = run_sa_only(
            ev, max_iter=24, T_init=95.0, alpha=0.90, seed=42
        )
        res_sa = evaluate_model_metrics(
            build_custom_model(mname, task),
            prep["X_tr_full"][:, sa_idx],
            prep["y_tr_full"],
            prep["X_test"][:, sa_idx],
            prep["y_test"],
            task,
            "3. SA Murni",
            p,
            len(sa_idx),
            sa_ms,
        )

        ahga_idx, ahga_ms, ahga_curve, k_pre = run_ahga_sa(
            ev,
            use_preselect=diag["rec_preselect"],
            n_pre_estimators=diag["rec_pre_est"],
            N=6,
            n_gen_stage1=2,
            n_gen_stage2=2,
            Cr=0.70,
            Mr=0.20,
            S=2,
            T_init=95.0,
            alpha=0.90,
            seed=42,
        )
        res_ahga = evaluate_model_metrics(
            build_custom_model(mname, task),
            prep["X_tr_full"][:, ahga_idx],
            prep["y_tr_full"],
            prep["X_test"][:, ahga_idx],
            prep["y_test"],
            task,
            "4. AHGA-SA (Proposed)",
            p,
            len(ahga_idx),
            ahga_ms,
        )

        # Layer-2 GridSearchCV matching streamlit_app.py defaults
        if "SVR" in mname:
            grid = {"C": [1.0, 5.0, 10.0, 25.0], "gamma": ["scale", 0.01, 0.05], "kernel": ["rbf"], "epsilon": [0.05, 0.1]}
            scoring_cv = "neg_root_mean_squared_error"
        elif "SVC" in mname:
            grid = {"C": [1.0, 5.0, 10.0, 25.0], "gamma": ["scale", 0.01, 0.05], "kernel": ["rbf"]}
            scoring_cv = "f1_macro" if fit_metric == "F1-Macro" else "accuracy"
        else:
            grid = {"n_estimators": [80, 120, 150], "max_depth": [3, 4, 6], "learning_rate": [0.05, 0.08, 0.1]}
            scoring_cv = (
                "f1_macro"
                if (task == "Klasifikasi" and fit_metric == "F1-Macro")
                else ("accuracy" if task == "Klasifikasi" else "neg_root_mean_squared_error")
            )

        gs = GridSearchCV(build_custom_model(mname, task), grid, cv=5, scoring=scoring_cv, n_jobs=1)
        gs.fit(prep["X_tr_full"][:, ahga_idx], prep["y_tr_full"])
        res_tuned = evaluate_model_metrics(
            gs.best_estimator_,
            prep["X_tr_full"][:, ahga_idx],
            prep["y_tr_full"],
            prep["X_test"][:, ahga_idx],
            prep["y_test"],
            task,
            f"{mname} [AHGA-SA + Tuned]",
            p,
            len(ahga_idx),
            0.0,
        )

        bench_df = benchmark_all_models(prep, ahga_idx, "AHGA-SA", task)

        sel_names = [prep["feature_names"][i] for i in ahga_idx]
        attr = compute_feature_attribution(
            res_tuned["_model"],
            mname,
            task,
            prep["X_tr_full"][:, ahga_idx],
            prep["X_test"][:, ahga_idx],
            prep["y_test"],
            sel_names,
        )

        curves_df = pd.concat([ga_curve, sa_curve, ahga_curve], ignore_index=True)
        res_list = [res_base, res_ga, res_sa, res_ahga]

        experiments.append({
            "name": ds_name,
            "df": df,
            "target_col": target_col,
            "diag": diag,
            "prep": prep,
            "res_list": res_list,
            "res_tuned": res_tuned,
            "best_params": gs.best_params_,
            "bench_df": bench_df,
            "curves_df": curves_df,
            "ahga_idx": ahga_idx,
            "sel_names": sel_names,
            "attr": attr,
            "k_pre": k_pre,
            "eval_calls": ev.total_calls,
            "cache_hits": ev.cache_hits,
        })

        def _clean(r: dict) -> dict:
            out = {}
            for k, v in r.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, float) and np.isnan(v):
                    out[k] = None
                elif isinstance(v, (np.floating, np.integer)):
                    out[k] = v.item()
                else:
                    out[k] = v
            return out

        summary_json.append({
            "dataset": ds_name,
            "target": target_col,
            "n": diag["n_samples"],
            "p": diag["n_features"],
            "high_corr_pairs": diag["high_corr_pairs"],
            "top_corrs": diag["top_target_corrs"],
            "task": task,
            "rec_model": mname,
            "rec_fitness": fit_metric,
            "k_pre": k_pre,
            "eval_calls": ev.total_calls,
            "cache_hits": ev.cache_hits,
            "fs_results": [_clean(r) for r in res_list],
            "tuned_result": _clean(res_tuned),
            "best_params": gs.best_params_,
            "selected_features": sel_names,
            "benchmark_4_models": bench_df.to_dict(orient="records"),
            "top_5_attr": attr["summary_df"].tail(5).iloc[::-1].to_dict(orient="records"),
            "attr_method": attr["method"],
        })

    # Save JSON summary
    (OUT_DIR / "verified_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 1. Figure 01: EDA 5 Datasets
    fig, axes = plt.subplots(len(experiments), 2, figsize=(13, 3.2 * len(experiments)))
    for i, exp in enumerate(experiments):
        df = exp["df"]
        tcol = exp["target_col"]
        diag = exp["diag"]
        top_x = diag["top_target_corrs"][0]
        ax1, ax2 = axes[i, 0], axes[i, 1]
        if diag["task"] == "Klasifikasi":
            vc = df[tcol].value_counts().sort_index()
            bars = ax1.bar(vc.index.astype(str), vc.values, color=PALETTE[: len(vc)])
            for b in bars:
                h = b.get_height()
                ax1.annotate(
                    f"{int(h)} ({h/len(df)*100:.1f}%)",
                    (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                )
            ax1.set_ylim(0, max(vc.values) * 1.18)
            ax1.set_ylabel("Frekuensi")

            groups = [df[df[tcol] == cls][top_x].dropna() for cls in sorted(df[tcol].unique())]
            bp = ax2.boxplot(groups, tick_labels=[str(c) for c in sorted(df[tcol].unique())], patch_artist=True)
            for patch, col in zip(bp["boxes"], PALETTE):
                patch.set_facecolor(col)
                patch.set_alpha(0.7)
            ax2.set_xlabel(f"Kelas Target ({tcol})")
            ax2.set_ylabel(top_x)
        else:
            ax1.hist(df[tcol].dropna(), bins=25, color="#1D4ED8", alpha=0.8, edgecolor="white")
            ax1.axvline(df[tcol].mean(), color="#DC2626", linestyle="--", label=f"Mean: {df[tcol].mean():.2f}")
            ax1.legend(fontsize=8.5)
            ax1.set_ylabel("Frekuensi")

            valid = df[[top_x, tcol]].dropna().sort_values(top_x)
            ax2.scatter(valid[top_x], valid[tcol], alpha=0.55, color="#0284C7", s=18)
            coef = np.polyfit(valid[top_x], valid[tcol], 2)
            ax2.plot(valid[top_x], np.polyval(coef, valid[top_x]), color="#DC2626", linewidth=2, label="Tren Kuadratik")
            ax2.legend(fontsize=8.5)
            ax2.set_xlabel(top_x)
            ax2.set_ylabel(tcol)
        ax1.set_title(f"{exp['name']}\nDistribusi Target: {tcol}", fontweight="bold", fontsize=10)
        ax2.set_title(f"Hubungan Prediktor Terkuat ({top_x}) vs {tcol}", fontweight="bold", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_visualisasi_eda_5_dataset.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Figure 02: Convergence, Feature Pruning, Test Comparison
    fig, axes = plt.subplots(len(experiments), 3, figsize=(15.5, 3.4 * len(experiments)))
    for i, exp in enumerate(experiments):
        curves = exp["curves_df"]
        df_res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in exp["res_list"]])
        task = exp["diag"]["task"]
        ax1, ax2, ax3 = axes[i, 0], axes[i, 1], axes[i, 2]
        for m_name, col in METHOD_COLORS.items():
            sub = curves[curves["Metode"] == m_name]
            ax1.plot(sub["Evaluasi"], sub["Best_Fitness"], marker="o", markersize=3.5, color=col, label=m_name)
            ax2.step(sub["Evaluasi"], sub["Jumlah_Fitur"], where="post", marker="s", markersize=3, color=col, label=m_name)

        ax1.set_title(f"{exp['name']}\nKonvergensi ({exp['diag']['rec_fitness']})", fontweight="bold", fontsize=9.5)
        ax1.set_xlabel("Langkah Evaluasi")
        ax1.set_ylabel("Best Fitness")
        ax1.legend(fontsize=8)

        ax2.set_title("Dinamika Pemangkasan Fitur", fontweight="bold", fontsize=9.5)
        ax2.set_xlabel("Langkah Evaluasi")
        ax2.set_ylabel("Jumlah Fitur Aktif")
        ax2.legend(fontsize=8)

        metric_col = "F1-Macro (%)" if task == "Klasifikasi" else "RMSE"
        vals = df_res[metric_col].values
        reds = df_res["Reduksi (%)"].values
        bars = ax3.bar(["Baseline", "GA", "SA", "AHGA-SA"], vals, color=["#64748B", "#D97706", "#059669", "#1D4ED8"], edgecolor="#1E293B")
        for b, r_pct in zip(bars, reds):
            h = b.get_height()
            ax3.annotate(f"{h:.2f}\n(-{r_pct:.0f}%)", (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax3.set_ylim(0, max(vals) * 1.25)
        ax3.set_title(f"Performa Test Set ({metric_col})", fontweight="bold", fontsize=9.5)
        ax3.set_ylabel(metric_col)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_bukti_konvergensi_dan_performa_5_dataset.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Figure 03: Tuned Diagnostics
    fig, axes = plt.subplots(len(experiments), 2, figsize=(13.5, 3.4 * len(experiments)))
    for i, exp in enumerate(experiments):
        prep = exp["prep"]
        task = exp["diag"]["task"]
        tuned = exp["res_tuned"]
        y_true, y_pred = prep["y_test"], tuned["_y_pred"]
        ax1, ax2 = axes[i, 0], axes[i, 1]
        if task == "Klasifikasi":
            cm = confusion_matrix(y_true, y_pred)
            im = ax1.imshow(cm, cmap="Blues")
            for r in range(cm.shape[0]):
                for c in range(cm.shape[1]):
                    ax1.text(c, r, str(cm[r, c]), ha="center", va="center",
                             color="white" if cm[r, c] > cm.max() / 2 else "#0F172A", fontweight="bold")
            ax1.set_title(f"{exp['name']}\nConfusion Matrix (MCC={tuned['MCC']}, F1={tuned['F1-Macro (%)']}%)", fontweight="bold", fontsize=9.5)
            ax1.set_xlabel("Prediksi")
            ax1.set_ylabel("Aktual")

            probs = tuned["_model"].predict_proba(prep["X_test"][:, exp["ahga_idx"]])
            fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
            ax2.plot(fpr, tpr, color="#1D4ED8", linewidth=2.2, label=f"AUC = {tuned['AUC-ROC (%)']}%")
            ax2.fill_between(fpr, tpr, alpha=0.14, color="#1D4ED8")
            ax2.plot([0, 1], [0, 1], "--", color="#64748B")
            ax2.set_title("Kurva ROC (Held-Out Test Set)", fontweight="bold", fontsize=9.5)
            ax2.set_xlabel("False Positive Rate")
            ax2.set_ylabel("True Positive Rate")
            ax2.legend(loc="lower right", fontsize=8.5)
        else:
            order = np.argsort(y_true)
            ax1.plot(np.arange(len(y_true)), y_true[order], color="#059669", linewidth=2, label="Aktual (y)")
            ax1.plot(np.arange(len(y_true)), y_pred[order], "--", color="#1D4ED8", linewidth=2, label="Prediksi (y_hat)")
            ax1.set_title(f"{exp['name']}\nGaris Aktual vs Prediksi (R2={tuned['R2-Score']})", fontweight="bold", fontsize=9.5)
            ax1.set_xlabel("Sampel Test Terurut")
            ax1.set_ylabel(exp["target_col"])
            ax1.legend(fontsize=8.5)

            lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
            ax2.scatter(y_true, y_pred, color="#1D4ED8", alpha=0.65, s=22)
            ax2.plot([lo, hi], [lo, hi], "--", color="#059669", linewidth=2, label="Ideal y = x")
            ax2.set_title(f"Scatter Aktual vs Prediksi (RMSE={tuned['RMSE']})", fontweight="bold", fontsize=9.5)
            ax2.set_xlabel("Aktual")
            ax2.set_ylabel("Prediksi")
            ax2.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_diagnostik_prediksi_tuned_5_dataset.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Figure 04: Feature Attribution (Top 8 per dataset)
    fig, axes = plt.subplots(len(experiments), 1, figsize=(11, 2.9 * len(experiments)))
    for i, exp in enumerate(experiments):
        ax = axes[i]
        dom = exp["attr"]["summary_df"].tail(8)
        ax.barh(dom["Fitur"], dom["Kontribusi (%)"], color="#1D4ED8", alpha=0.85)
        for idx_bar, val in enumerate(dom["Kontribusi (%)"]):
            ax.text(val + 0.4, idx_bar, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xlim(0, max(dom["Kontribusi (%)"]) * 1.18)
        ax.set_title(
            f"{exp['name']} — Top Fitur Terpilih ({exp['attr']['method']}, {len(exp['sel_names'])} fitur)",
            fontweight="bold", fontsize=9.5,
        )
        ax.set_xlabel("Kontribusi (%)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_kontribusi_fitur_terpilih_5_dataset.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved 4 PNG figures and verified_summary.json to:", OUT_DIR)


if __name__ == "__main__":
    run_all()
