"""Run real parameter sensitivity experiments on ahga_engine for Chapter IV of the Word report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ahga_engine import (
    BUILTIN_DATASETS,
    FitnessEvaluator,
    analyze_and_recommend,
    build_custom_model,
    evaluate_model_metrics,
    generate_builtin_dataset,
    preprocess_dataset,
    run_ahga_sa,
)

OUT_DIR = PROJECT_DIR / "hasil_pembuktian_ahgasa"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_sensitivity() -> None:
    # 1 Classification (Risiko Kredit) + 1 Regression (Manufaktur Kimia)
    targets = [
        (BUILTIN_DATASETS[1], "Klasifikasi", "F1-Macro (%)"),
        (BUILTIN_DATASETS[2], "Regresi", "RMSE"),
    ]
    results: dict[str, list[dict]] = {"Klasifikasi": [], "Regresi": []}

    for ds_name, expected_task, primary_key in targets:
        df = generate_builtin_dataset(ds_name)
        tcol = df.columns[-1]
        diag = analyze_and_recommend(df, tcol)
        task = diag["task"]
        assert task == expected_task
        mname = diag["rec_model"]
        fit_m = diag["rec_fitness"]
        prep = preprocess_dataset(df, tcol, [], task, random_state=10)
        p = len(prep["feature_names"])

        configs = [
            ("Default (N=6, Mr=0.20, a=0.90, l=0.005, 3-CV)", dict(N=6, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.005, cv=3)),
            ("Populasi N=4", dict(N=4, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.005, cv=3)),
            ("Populasi N=10", dict(N=10, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.005, cv=3)),
            ("Mutasi Mr=0.05 (Rendah)", dict(N=6, Mr=0.05, alpha=0.90, T_init=95.0, lam=0.005, cv=3)),
            ("Mutasi Mr=0.40 (Tinggi)", dict(N=6, Mr=0.40, alpha=0.90, T_init=95.0, lam=0.005, cv=3)),
            ("Pendinginan alpha=0.75 (Cepat)", dict(N=6, Mr=0.20, alpha=0.75, T_init=95.0, lam=0.005, cv=3)),
            ("Pendinginan alpha=0.98 (Lambat)", dict(N=6, Mr=0.20, alpha=0.98, T_init=95.0, lam=0.005, cv=3)),
            ("Parsimoni lambda=0.000 (Tanpa Penalti)", dict(N=6, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.000, cv=3)),
            ("Parsimoni lambda=0.030 (Agresif)", dict(N=6, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.030, cv=3)),
            ("Validasi Holdout 16% (cv=1)", dict(N=6, Mr=0.20, alpha=0.90, T_init=95.0, lam=0.005, cv=1)),
        ]

        for label, cfg in configs:
            ev = FitnessEvaluator(
                prep["X_int_tr"],
                prep["y_int_tr"],
                prep["X_val"],
                prep["y_val"],
                task=task,
                model_name=mname,
                metric_name=fit_m,
                cv_folds=cfg["cv"],
                parsimony_lambda=cfg["lam"],
                X_tr_full=prep["X_tr_full"],
                y_tr_full=prep["y_tr_full"],
            )
            idx, fs_ms, _, k_pre = run_ahga_sa(
                ev,
                use_preselect=diag["rec_preselect"],
                n_pre_estimators=diag["rec_pre_est"],
                N=cfg["N"],
                n_gen_stage1=2,
                n_gen_stage2=2,
                Cr=0.70,
                Mr=cfg["Mr"],
                S=2,
                T_init=cfg["T_init"],
                alpha=cfg["alpha"],
                seed=42,
            )
            res = evaluate_model_metrics(
                build_custom_model(mname, task),
                prep["X_tr_full"][:, idx],
                prep["y_tr_full"],
                prep["X_test"][:, idx],
                prep["y_test"],
                task,
                label,
                p,
                len(idx),
                fs_ms,
            )
            row = {
                "Skenario": label,
                "Jumlah Fitur": int(res["Jumlah Fitur"]),
                "Reduksi (%)": float(res["Reduksi (%)"]),
                "Metrik Utama": float(res[primary_key]),
                "Metrik Sekunder": float(res["Accuracy (%)"] if task == "Klasifikasi" else res["R2-Score"]),
                "FS Time (ms)": float(res["FS Time (ms)"]),
                "Eval Calls": int(ev.total_calls),
                "Cache Hits": int(ev.cache_hits),
            }
            results[task].append(row)
            print(f"[{task}] {label}: k={row['Jumlah Fitur']} (-{row['Reduksi (%)']}%), {primary_key}={row['Metrik Utama']}, sec={row['Metrik Sekunder']}, time={row['FS Time (ms)']}ms")

    (OUT_DIR / "param_sensitivity.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Create a clean 2-panel visualization of parameter sensitivity
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#f8fafc"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, (task_lbl, metric_lbl, color) in zip(
        axes,
        [("Klasifikasi", "F1-Macro (%) — Risiko Kredit", "#1D4ED8"), ("Regresi", "RMSE — Manufaktur Kimia", "#059669")],
    ):
        rows = results[task_lbl]
        labels = [r["Skenario"].split(" (")[0] if "Default" not in r["Skenario"] else "Default" for r in rows]
        vals = [r["Metrik Utama"] for r in rows]
        feats = [r["Jumlah Fitur"] for r in rows]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=color, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(metric_lbl, fontweight="bold")
        ax.set_title(f"Sensitivitas Parameter ({task_lbl})", fontweight="bold", fontsize=10.5)
        ax.set_xlim(0, max(vals) * 1.24)
        for b, v, k in zip(bars, vals, feats):
            ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.2f} ({k} fitur)", va="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_sensitivitas_parameter.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved param_sensitivity.json and 05_sensitivitas_parameter.png")


if __name__ == "__main__":
    run_sensitivity()
