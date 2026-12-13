"""AHGA-SA Studio: Metaheuristic feature selection and two-layer predictive optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import GridSearchCV

from ahga_engine import (
    BUILTIN_DATASETS,
    MODEL_TECHNICAL_SPECS,
    FitnessEvaluator,
    analyze_and_recommend,
    benchmark_all_models,
    build_custom_model,
    compute_feature_attribution,
    evaluate_model_metrics,
    export_pipeline_bytes,
    generate_builtin_dataset,
    get_candidate_models,
    preprocess_dataset,
    run_ahga_sa,
    run_ga_only,
    run_sa_only,
    suggest_id_columns,
    target_correlation_table,
    transform_new_dataframe,
)

# ==============================================================================
# KONFIGURASI HALAMAN & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="AHGA-SA Studio | Feature Selection & Predictive Optimization",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "wb_history" not in st.session_state:
    st.session_state["wb_history"] = []

PALETTE = ["#1D4ED8", "#059669", "#D97706", "#7C3AED"]
METHOD_COLORS = {
    "GA Murni": "#D97706",
    "SA Murni": "#059669",
    "AHGA-SA (Proposed)": "#1D4ED8",
}


# ==============================================================================
# FUNGSI CACHED UNTUK PERFORMA OPTIMAL
# ==============================================================================
@st.cache_data(max_entries=10)
def cached_builtin_dataset(name: str) -> pd.DataFrame:
    return generate_builtin_dataset(name)


@st.cache_data(max_entries=20)
def cached_diagnosis(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    return analyze_and_recommend(df, target_col)


@st.cache_data(max_entries=20)
def cached_target_corr(
    df: pd.DataFrame, target_col: str, drop_cols: tuple[str, ...], task: str
) -> pd.DataFrame:
    return target_correlation_table(df, target_col, list(drop_cols), task)


@st.cache_data(max_entries=10)
def cached_attribution(
    _model: Any,
    model_name: str,
    task: str,
    X_tr_sel: np.ndarray,
    X_te_sel: np.ndarray,
    y_te_sel: np.ndarray,
    selected_names: tuple[str, ...],
    subset_sig: str,
) -> dict[str, Any]:
    _ = subset_sig  # Ensures cache key tracks model/subset identity cleanly
    return compute_feature_attribution(
        _model, model_name, task, X_tr_sel, X_te_sel, y_te_sel, list(selected_names)
    )


def _read_uploaded_csv(uploaded_file: Any) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin-1")


def _build_optimization_report_md(
    target_col: str,
    task: str,
    sim: dict[str, Any],
    lwb: dict[str, Any] | None,
) -> str:
    """Create a concise Markdown optimization report ready for documentation."""
    prep = sim["prep"]
    sel_ahga = [prep["feature_names"][i] for i in sim["selected_indices"]["AHGA-SA (Proposed)"]]
    lines = [
        "# Laporan Optimasi Model AHGA-SA Studio",
        "",
        f"- **Variabel Target:** `{target_col}` ({task})",
        f"- **Total Fitur Awal:** {len(prep['feature_names'])}",
        f"- **Fitur Terpilih AHGA-SA ({len(sel_ahga)}):** {', '.join(sel_ahga)}",
        "",
        "## Perbandingan Seleksi Fitur (Test Set)",
    ]
    res_df = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in sim["results"]]
    )
    headers = list(res_df.columns)
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in res_df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    if lwb is not None:
        ev = {k: v for k, v in lwb["eval"].items() if not k.startswith("_")}
        lines.extend(
            [
                "",
                "## Hasil Optimasi Lapis-2 (Model & Hyperparameter Terpilih)",
                f"- **Model:** {lwb['model_name']} pada subset `{lwb['subset_name']}`",
                f"- **Parameter Aktif:** `{ev.get('Konfigurasi Parameter', '-')}`",
            ]
        )
        for k, v in ev.items():
            if k not in {"Metode", "Konfigurasi Parameter"}:
                lines.append(f"- **{k}:** {v}")
    return "\n".join(lines)


# ==============================================================================
# HEADER & INDIKATOR PROGRES ALUR KERJA (NATIVE BADGES)
# ==============================================================================
st.title("AHGA-SA Studio", anchor=False)
st.caption(
    "Optimasi dua lapis: seleksi fitur metaheuristik (GA, SA, & AHGA-SA) "
    "dan tuning hyperparameter berbasis validasi anti-leakage."
)

badge_slot = st.empty()


# ==============================================================================
# NAVIGASI 4 TAB UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/query_stats: 1. Eksplorasi & diagnosis",
        ":material/biotech: 2. Seleksi fitur (AHGA-SA)",
        ":material/tune: 3. Benchmark & tuning model",
        ":material/rocket_launch: 4. Interpretabilitas & simulasi",
    ]
)

# ==============================================================================
# TAB 1: EKSPLORASI DATA & DIAGNOSIS OTOMATIS
# ==============================================================================
with tab1:
    with st.container(border=True):
        st.markdown("**Sumber data supervised**")
        c_src1, c_src2, c_src3, c_src4 = st.columns([1.0, 1.45, 1.05, 1.2])
        with c_src1:
            data_source = (
                st.segmented_control(
                    "Sumber dataset",
                    ["Dataset bawaan", "Unggah CSV"],
                    default="Dataset bawaan",
                    key="data_source_seg",
                )
                or "Dataset bawaan"
            )
        with c_src2:
            if data_source == "Dataset bawaan":
                selected_ds = st.selectbox(
                    "Studi kasus benchmark",
                    BUILTIN_DATASETS,
                    key="builtin_ds_select",
                )
                df_active = cached_builtin_dataset(selected_ds)
            else:
                uploaded_file = st.file_uploader(
                    "Unggah file CSV", type=["csv"], key="main_csv_uploader"
                )
                if uploaded_file is not None:
                    df_active = _read_uploaded_csv(uploaded_file)
                else:
                    st.caption("Menampilkan dataset bawaan sementara sebelum file diunggah.")
                    df_active = cached_builtin_dataset(BUILTIN_DATASETS[0])
        with c_src3:
            target_col = st.selectbox(
                "Variabel target (y)",
                df_active.columns,
                index=len(df_active.columns) - 1,
                key="target_col_select",
            )
        with c_src4:
            candidate_drop = [c for c in df_active.columns if c != target_col]
            suggested_drops = suggest_id_columns(df_active, target_col)
            drop_cols = st.multiselect(
                "Buang kolom ID / leakage",
                candidate_drop,
                default=[c for c in suggested_drops if c in candidate_drop],
                key="drop_cols_select",
            )

    df_clean = df_active.drop(columns=drop_cols, errors="ignore")
    if df_clean.shape[1] < 2:
        st.error(
            "Minimal harus ada 1 kolom prediktor selain variabel target.",
            icon=":material/error:",
        )
        st.stop()

    rec_info = cached_diagnosis(df_clean, target_col)

    # Sync Tab 2 defaults whenever dataset, target, or excluded columns change
    _diag_sig = (
        data_source,
        st.session_state.get("builtin_ds_select") if data_source == "Dataset bawaan" else getattr(st.session_state.get("main_csv_uploader"), "name", "upload"),
        target_col,
        tuple(drop_cols),
        rec_info["task"],
    )
    if st.session_state.get("_last_diag_sig") != _diag_sig:
        st.session_state["_last_diag_sig"] = _diag_sig
        for _k in (
            "fs_task_select",
            "fs_model_select",
            "fs_fitness_select",
            "fs_preselect_toggle",
            "fs_pre_est",
            "wb_model_select",
            "sim_results",
            "latest_wb",
            "bench_df",
        ):
            st.session_state.pop(_k, None)

    with st.grid(4, gap="medium"):
        st.metric(
            "Total observasi (n)",
            f"{rec_info['n_samples']:,}",
            delta="Split 64% / 16% / 20%",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Jumlah prediktor (p)",
            f"{rec_info['n_features']}",
            delta=f"{rec_info['n_num']} numerik · {rec_info['n_cat']} kategorik",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Kelengkapan data",
            f"{100 - rec_info['missing_pct']:.1f}%",
            delta=f"Missing {rec_info['missing_pct']:.2f}%",
            delta_color="normal" if rec_info["missing_pct"] < 5 else "inverse",
            border=True,
            height="stretch",
        )
        st.metric(
            "Multikolinearitas",
            f"{rec_info['high_corr_pairs']} pasang",
            delta="Korelasi |r| > 0.80",
            delta_color="off" if rec_info["high_corr_pairs"] == 0 else "inverse",
            border=True,
            height="stretch",
        )

    @st.fragment
    def render_eda_top_charts() -> None:
        col_v1, col_v2 = st.columns([1, 1.15], gap="medium")
        with col_v1:
            with st.container(border=True):
                st.markdown(f"**Distribusi variabel target (`{target_col}`)**")
                if rec_info["task"] == "Klasifikasi":
                    vc_df = df_clean[target_col].value_counts().reset_index()
                    vc_df.columns = [target_col, "Frekuensi"]
                    vc_df["Persentase"] = (
                        vc_df["Frekuensi"] / max(vc_df["Frekuensi"].sum(), 1) * 100
                    ).round(1)
                    vc_df["Label"] = vc_df.apply(
                        lambda r: f"{r['Frekuensi']} ({r['Persentase']}%)", axis=1
                    )
                    fig_t = px.bar(
                        vc_df,
                        x=target_col,
                        y="Frekuensi",
                        color=target_col,
                        text="Label",
                        color_discrete_sequence=PALETTE,
                    )
                    fig_t.update_layout(
                        height=330, showlegend=False, margin=dict(t=15, b=15, l=15, r=15)
                    )
                    st.plotly_chart(
                        fig_t,
                        theme="streamlit",
                        alt=f"Distribusi kelas target {target_col}",
                    )
                else:
                    n_bins = st.slider("Jumlah bin histogram", 10, 80, 30, step=5, key="hist_bins")
                    fig_t = px.histogram(
                        df_clean,
                        x=target_col,
                        nbins=n_bins,
                        marginal="box",
                        color_discrete_sequence=["#1D4ED8"],
                    )
                    fig_t.update_layout(height=280, margin=dict(t=15, b=15, l=15, r=15))
                    st.plotly_chart(
                        fig_t,
                        theme="streamlit",
                        alt=f"Histogram distribusi target kontinu {target_col}",
                    )

        with col_v2:
            with st.container(border=True):
                st.markdown("**Eksplorasi prediktor (X) terhadap target (y)**")
                num_x_cols = (
                    df_clean.drop(columns=[target_col])
                    .select_dtypes(include=[np.number])
                    .columns.tolist()
                )
                if num_x_cols:
                    default_x = (
                        rec_info["top_target_corrs"][0]
                        if rec_info["top_target_corrs"]
                        and rec_info["top_target_corrs"][0] in num_x_cols
                        else num_x_cols[0]
                    )
                    ex1, ex2 = st.columns([1.8, 1.0], vertical_alignment="bottom")
                    with ex1:
                        explore_feat = st.selectbox(
                            "Pilih prediktor (X)",
                            num_x_cols,
                            index=num_x_cols.index(default_x),
                            key="eda_explore_feat",
                        )
                    if rec_info["task"] == "Klasifikasi":
                        with ex2:
                            plot_kind = (
                                st.segmented_control(
                                    "Jenis plot",
                                    ["Box", "Violin"],
                                    default="Box",
                                    key="eda_plot_kind",
                                )
                                or "Box"
                            )
                        plot_fn = px.box if plot_kind == "Box" else px.violin
                        kw = dict(points="outliers") if plot_kind == "Box" else dict(box=True)
                        fig_xy = plot_fn(
                            df_clean,
                            x=target_col,
                            y=explore_feat,
                            color=target_col,
                            color_discrete_sequence=PALETTE,
                            **kw,
                        )
                        fig_xy.update_layout(
                            height=275, showlegend=False, margin=dict(t=10, b=15, l=15, r=15)
                        )
                    else:
                        with ex2:
                            show_trend = st.toggle("Garis tren", value=True, key="eda_trend")
                        fig_xy = px.scatter(
                            df_clean,
                            x=explore_feat,
                            y=target_col,
                            opacity=0.72,
                            color=explore_feat,
                            color_continuous_scale="Blues",
                        )
                        if show_trend:
                            _d = df_clean[[explore_feat, target_col]].dropna()
                            if len(_d) > 2 and _d[explore_feat].std() > 0:
                                _coef = np.polyfit(_d[explore_feat], _d[target_col], 1)
                                _xs = np.linspace(
                                    _d[explore_feat].min(), _d[explore_feat].max(), 60
                                )
                                fig_xy.add_trace(
                                    go.Scatter(
                                        x=_xs,
                                        y=np.polyval(_coef, _xs),
                                        mode="lines",
                                        name="Tren linier",
                                        line=dict(color="#DC2626", width=2.5, dash="dash"),
                                    )
                                )
                        fig_xy.update_layout(
                            height=275, showlegend=False, margin=dict(t=10, b=15, l=15, r=15)
                        )
                    st.plotly_chart(
                        fig_xy,
                        theme="streamlit",
                        alt=f"Hubungan {explore_feat} terhadap {target_col}",
                    )
                else:
                    st.caption("Tidak ada kolom numerik untuk diplot terhadap target.")

    render_eda_top_charts()

    col_m1, col_m2 = st.columns([1.15, 1.0], gap="medium")
    with col_m1:
        with st.container(border=True):
            st.markdown("**Heatmap korelasi antar-prediktor**")
            num_df = df_clean.drop(columns=[target_col]).select_dtypes(include=[np.number])
            if num_df.shape[1] > 1:
                heat_feats = st.multiselect(
                    "Fitur yang ditampilkan (default 14 pertama)",
                    num_df.columns.tolist(),
                    default=num_df.columns.tolist()[:14],
                    key="heat_feats",
                )
                if len(heat_feats) > 1:
                    corr = num_df[heat_feats].corr()
                    fig_c = px.imshow(
                        corr,
                        text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                    )
                    fig_c.update_layout(height=340, margin=dict(t=15, b=15, l=15, r=15))
                    st.plotly_chart(
                        fig_c,
                        theme="streamlit",
                        alt="Heatmap korelasi Pearson antar-prediktor numerik",
                    )
                else:
                    st.caption("Pilih minimal 2 fitur untuk menampilkan heatmap.")
            else:
                st.caption("Minimal diperlukan 2 fitur numerik untuk heatmap korelasi.")

    with col_m2:
        with st.container(border=True):
            st.markdown("**Statistik deskriptif & sampel data**")
            sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(
                ["Statistik", "Sampel", "Missing", "Korelasi target"]
            )
            with sub_t1:
                num_desc = df_clean.select_dtypes(include=[np.number])
                if not num_desc.empty:
                    desc_df = (
                        num_desc.describe()
                        .T[["count", "mean", "std", "min", "50%", "max"]]
                        .round(2)
                    )
                    st.dataframe(
                        desc_df,
                        height=290,
                        alt="Ringkasan statistik deskriptif fitur numerik",
                    )
                else:
                    st.dataframe(
                        df_clean.describe().T,
                        height=290,
                        alt="Ringkasan statistik deskriptif kolom kategorik",
                    )
            with sub_t2:
                n_rows_show = st.slider("Jumlah baris", 5, 50, 10, key="n_rows_show")
                st.dataframe(
                    df_clean.head(n_rows_show),
                    height=245,
                    alt="Sampel baris awal dataset aktif",
                )
            with sub_t3:
                miss_df = (
                    (df_clean.isna().mean() * 100)
                    .round(2)
                    .reset_index()
                    .rename(columns={"index": "Kolom", 0: "Missing (%)"})
                    .sort_values("Missing (%)", ascending=False)
                )
                st.dataframe(
                    miss_df,
                    height=290,
                    hide_index=True,
                    column_config={
                        "Missing (%)": st.column_config.ProgressColumn(
                            "Missing (%)", min_value=0, max_value=100, format="%.2f%%"
                        )
                    },
                    alt="Persentase missing value per kolom",
                )
            with sub_t4:
                tc_df = cached_target_corr(
                    df_active, target_col, tuple(drop_cols), rec_info["task"]
                ).head(12)
                if len(tc_df) > 0:
                    fig_tc = px.bar(
                        tc_df.sort_values("Korelasi |r|"),
                        x="Korelasi |r|",
                        y="Fitur",
                        orientation="h",
                        color="Korelasi (r)",
                        color_continuous_scale="RdBu_r",
                        range_color=[-1, 1],
                    )
                    fig_tc.update_layout(height=290, margin=dict(t=5, b=5, l=5, r=5))
                    st.plotly_chart(
                        fig_tc,
                        theme="streamlit",
                        alt="Peringkat korelasi prediktor terhadap variabel target",
                    )

    top_corr_str = ", ".join(rec_info["top_target_corrs"]) if rec_info["top_target_corrs"] else "-"
    rec_spec = MODEL_TECHNICAL_SPECS.get(
        rec_info["rec_model"], {"jenis": rec_info["rec_model"], "detail": ""}
    )
    with st.container(border=True):
        st.subheader("Diagnosis data & rekomendasi metode pemodelan", icon=":material/psychology:")
        with st.container(horizontal=True):
            st.badge(f"Tugas: {rec_info['task']}", color="blue")
            st.badge(f"Rekomendasi: {rec_info['rec_model']}", color="green")
            st.badge(f"Pembanding: {rec_info['alt_model']}", color="violet")
            st.badge(f"Metrik fitness: {rec_info['rec_fitness']}", color="orange")
        st.markdown(
            f"**Diagnosis struktur data:** {rec_info['diag_summary']} "
            f"Prediktor dengan korelasi linier tertinggi terhadap target: **{top_corr_str}**."
        )
        st.markdown(f"**Spesifikasi model ({rec_spec['jenis']}):** {rec_info['reason']}")


# ==============================================================================
# TAB 2: SELEKSI FITUR METAHEURISTIK (GA, SA & AHGA-SA)
# ==============================================================================
with tab2:
    with st.container(border=True):
        st.markdown("**Panel kontrol seleksi fitur (GA murni, SA murni, & AHGA-SA)**")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        with r1c1:
            task_override = st.selectbox(
                "Jenis tugas supervised",
                ["Klasifikasi", "Regresi"],
                index=0 if rec_info["task"] == "Klasifikasi" else 1,
                key="fs_task_select",
            )
        with r1c2:
            model_options = get_candidate_models(task_override)
            default_idx = (
                model_options.index(rec_info["rec_model"])
                if rec_info["rec_model"] in model_options
                else 0
            )
            selected_model = st.selectbox(
                "Evaluator model utama", model_options, index=default_idx, key="fs_model_select"
            )
        with r1c3:
            fitness_options = (
                ["Accuracy", "F1-Macro"]
                if task_override == "Klasifikasi"
                else ["Neg-RMSE", "R2-Score"]
            )
            def_fit_idx = (
                fitness_options.index(rec_info["rec_fitness"])
                if rec_info["rec_fitness"] in fitness_options
                else 0
            )
            selected_fitness = st.selectbox(
                "Metrik fitness optimasi",
                fitness_options,
                index=def_fit_idx,
                key="fs_fitness_select",
            )
        with r1c4:
            val_mode = st.selectbox(
                "Protokol validasi fitness",
                ["3-Fold CV (Generalisasi Tinggi)", "Holdout 16% (Cepat)"],
                index=0,
                key="fs_val_mode",
            )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            use_preselect = st.toggle(
                "Praseleksi hibrida (XGBoost + MI)",
                value=rec_info["rec_preselect"],
                key="fs_preselect_toggle",
            )
        with r2c2:
            n_pre_est = st.slider(
                "Estimator praseleksi", 5, 30, rec_info["rec_pre_est"], key="fs_pre_est"
            )
        with r2c3:
            parsimony_lambda = st.slider(
                "Bobot parsimoni (λ)",
                0.0,
                0.08,
                0.005,
                step=0.005,
                help="Penalti proporsional jumlah fitur agar subset tetap ringkas tanpa mengorbankan performa.",
                key="fs_parsimony",
            )
        with r2c4:
            n_gens_ahga = st.slider(
                "Generasi per tahap AHGA-SA", 1, 4, 2, key="fs_gens_ahga"
            )

        r3c1, r3c2, r3c3, r3c4, r3c5, r3c6 = st.columns(6)
        with r3c1:
            pop_size = st.slider("Populasi (N)", 4, 16, 6, step=2, key="fs_pop")
        with r3c2:
            cr_rate = st.slider("Crossover (Cr)", 0.4, 0.95, 0.70, step=0.05, key="fs_cr")
        with r3c3:
            mr_rate = st.slider("Mutasi (Mr)", 0.05, 0.50, 0.20, step=0.05, key="fs_mr")
        with r3c4:
            t_init = st.slider("Suhu awal (T0)", 20.0, 150.0, 95.0, step=5.0, key="fs_t0")
        with r3c5:
            alpha_cool = st.slider("Cooling (alpha)", 0.70, 0.99, 0.90, step=0.01, key="fs_alpha")
        with r3c6:
            rand_seed = int(st.number_input("Random seed", 1, 9999, 42, key="fs_seed"))

        run_fs_btn = st.button(
            "Jalankan optimasi seleksi fitur (GA, SA, AHGA-SA)",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="run_fs_btn",
        )

    if run_fs_btn:
        with st.status(
            "Menjalankan praproses anti-leakage dan simulasi metaheuristik...", expanded=True
        ) as fs_status:
            st.write("Praproses 3-tier anti-leakage & evaluasi baseline (semua fitur)...")
            prep = preprocess_dataset(df_active, target_col, drop_cols, task_override, random_state=10)
            all_idx = np.arange(len(prep["feature_names"]))

            cv_folds_fs = 3 if val_mode.startswith("3-Fold") else 1
            evaluator = FitnessEvaluator(
                prep["X_int_tr"],
                prep["y_int_tr"],
                prep["X_val"],
                prep["y_val"],
                task=task_override,
                model_name=selected_model,
                metric_name=selected_fitness,
                cv_folds=cv_folds_fs,
                parsimony_lambda=parsimony_lambda,
                X_tr_full=prep["X_tr_full"],
                y_tr_full=prep["y_tr_full"],
            )

            base_mod = build_custom_model(selected_model, task_override, fast_mode=False)
            res_base = evaluate_model_metrics(
                base_mod,
                prep["X_tr_full"],
                prep["y_tr_full"],
                prep["X_test"],
                prep["y_test"],
                task_override,
                "1. Baseline (Semua Fitur)",
                len(all_idx),
                len(all_idx),
                0.0,
            )

            st.write("Menjalankan GA murni...")
            ga_idx, ga_ms, ga_curve = run_ga_only(
                evaluator,
                N=pop_size,
                generations=max(3, 24 // pop_size),
                Cr=cr_rate,
                Mr=mr_rate,
                S=2,
                seed=rand_seed,
            )
            res_ga = evaluate_model_metrics(
                build_custom_model(selected_model, task_override, fast_mode=False),
                prep["X_tr_full"][:, ga_idx],
                prep["y_tr_full"],
                prep["X_test"][:, ga_idx],
                prep["y_test"],
                task_override,
                "2. GA Murni",
                len(all_idx),
                len(ga_idx),
                ga_ms,
            )

            st.write("Menjalankan SA murni...")
            sa_idx, sa_ms, sa_curve = run_sa_only(
                evaluator,
                max_iter=max(18, pop_size * 4),
                T_init=t_init,
                alpha=alpha_cool,
                seed=rand_seed,
            )
            res_sa = evaluate_model_metrics(
                build_custom_model(selected_model, task_override, fast_mode=False),
                prep["X_tr_full"][:, sa_idx],
                prep["y_tr_full"],
                prep["X_test"][:, sa_idx],
                prep["y_test"],
                task_override,
                "3. SA Murni",
                len(all_idx),
                len(sa_idx),
                sa_ms,
            )

            st.write("Menjalankan AHGA-SA (4-tahap memetik + kompresi kardinalitas)...")
            ahga_idx, ahga_ms, ahga_curve, n_pre_kept = run_ahga_sa(
                evaluator,
                use_preselect=use_preselect,
                n_pre_estimators=n_pre_est,
                N=pop_size,
                n_gen_stage1=n_gens_ahga,
                n_gen_stage2=n_gens_ahga,
                Cr=cr_rate,
                Mr=mr_rate,
                S=2,
                T_init=t_init,
                alpha=alpha_cool,
                seed=rand_seed,
            )
            res_ahga = evaluate_model_metrics(
                build_custom_model(selected_model, task_override, fast_mode=False),
                prep["X_tr_full"][:, ahga_idx],
                prep["y_tr_full"],
                prep["X_test"][:, ahga_idx],
                prep["y_test"],
                task_override,
                "4. AHGA-SA (Proposed)",
                len(all_idx),
                len(ahga_idx),
                ahga_ms,
            )

            st.session_state["sim_results"] = {
                "prep": prep,
                "task": task_override,
                "model_name": selected_model,
                "fitness_name": selected_fitness,
                "val_mode": val_mode,
                "results": [res_base, res_ga, res_sa, res_ahga],
                "curves": pd.concat([ga_curve, sa_curve, ahga_curve], ignore_index=True),
                "selected_indices": {
                    "Baseline (Semua Fitur)": all_idx,
                    "GA Murni": ga_idx,
                    "SA Murni": sa_idx,
                    "AHGA-SA (Proposed)": ahga_idx,
                },
                "n_pre_kept": n_pre_kept,
                "cache_hits": evaluator.cache_hits,
                "total_eval_calls": evaluator.total_calls,
            }
            # Clear stale Tab 3 tuning results and reset Tab 3 model selector to default
            st.session_state.pop("wb_model_select", None)
            st.session_state.pop("latest_wb", None)
            st.session_state.pop("bench_df", None)
            fs_status.update(
                label=(
                    f"Optimasi selesai ({evaluator.total_calls} evaluasi, "
                    f"{evaluator.cache_hits} cache hits)."
                ),
                state="complete",
                expanded=False,
            )
        st.success(
            "Seleksi fitur selesai. Lanjutkan ke Tab 3 untuk benchmark model & tuning hyperparameter.",
            icon=":material/check_circle:",
        )

    if "sim_results" in st.session_state:
        sim = st.session_state["sim_results"]
        curves_df = sim["curves"]
        res_df_all = pd.DataFrame(
            [{k: v for k, v in r.items() if not k.startswith("_")} for r in sim["results"]]
        )

        if sim["task"] == "Klasifikasi":
            key_metric, higher_better = "F1-Macro (%)", True
        else:
            key_metric, higher_better = "RMSE", False

        _cmp = res_df_all[res_df_all["Metode"] != "1. Baseline (Semua Fitur)"]
        _best_row = _cmp.loc[
            _cmp[key_metric].idxmax() if higher_better else _cmp[key_metric].idxmin()
        ]
        _base_row = res_df_all.iloc[0]
        _delta = float(_best_row[key_metric]) - float(_base_row[key_metric])
        _ahga_curve = curves_df[curves_df["Metode"] == "AHGA-SA (Proposed)"]
        _spark_fit = _ahga_curve["Best_Fitness"].tolist()
        _spark_feat = _ahga_curve["Jumlah_Fitur"].tolist()

        with st.grid(4, gap="medium"):
            st.metric(
                "Metode terbaik (test set)",
                _best_row["Metode"].split(". ", 1)[-1],
                delta=f"Validasi: {sim.get('val_mode', 'Holdout').split(' (')[0]}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                f"{key_metric} terbaik",
                f"{_best_row[key_metric]}",
                delta=f"{_delta:+.4f} vs baseline"
                if sim["task"] == "Regresi"
                else f"{_delta:+.2f}% vs baseline",
                delta_color="normal" if higher_better else "inverse",
                chart_data=_spark_fit if len(_spark_fit) > 1 else None,
                chart_type="line",
                border=True,
                height="stretch",
            )
            st.metric(
                "Fitur terpilih",
                f"{int(_best_row['Jumlah Fitur'])} / {int(_base_row['Jumlah Fitur'])}",
                delta=f"Reduksi {_best_row['Reduksi (%)']}%",
                delta_color="normal",
                chart_data=_spark_feat if len(_spark_feat) > 1 else None,
                chart_type="area",
                border=True,
                height="stretch",
            )
            st.metric(
                "Waktu seleksi terbaik",
                f"{_best_row['FS Time (ms)']} ms",
                delta=f"Praseleksi: {sim['n_pre_kept']} kandidat · {sim.get('cache_hits', 0)} cache hit",
                delta_color="off",
                border=True,
                height="stretch",
            )

        col_g1, col_g2 = st.columns(2, gap="medium")
        with col_g1:
            with st.container(border=True):
                st.markdown("**Kurva konvergensi fitness validasi**")
                fig_conv = px.line(
                    curves_df,
                    x="Evaluasi",
                    y="Best_Fitness",
                    color="Metode",
                    markers=True,
                    color_discrete_map=METHOD_COLORS,
                )
                fig_conv.update_layout(
                    height=340, hovermode="x unified", margin=dict(t=15, b=15, l=15, r=15)
                )
                st.plotly_chart(
                    fig_conv,
                    theme="streamlit",
                    alt="Kurva konvergensi fitness validasi GA, SA, dan AHGA-SA",
                )

        with col_g2:
            with st.container(border=True):
                st.markdown("**Dinamika pemangkasan jumlah fitur**")
                fig_feat = px.line(
                    curves_df,
                    x="Evaluasi",
                    y="Jumlah_Fitur",
                    color="Metode",
                    markers=True,
                    color_discrete_map=METHOD_COLORS,
                )
                fig_feat.update_layout(
                    height=340, hovermode="x unified", margin=dict(t=15, b=15, l=15, r=15)
                )
                st.plotly_chart(
                    fig_feat,
                    theme="streamlit",
                    alt="Dinamika jumlah fitur aktif sepanjang evaluasi metaheuristik",
                )

        col_h1, col_h2 = st.columns([1.0, 1.15], gap="medium")
        with col_h1:
            with st.container(border=True):
                st.markdown("**Perbandingan metrik held-out test set**")
                num_metric_cols = [
                    c
                    for c in res_df_all.columns
                    if c != "Metode" and pd.api.types.is_numeric_dtype(res_df_all[c])
                ]
                default_m = key_metric if key_metric in num_metric_cols else num_metric_cols[0]
                chosen_metric = st.selectbox(
                    "Pilih metrik",
                    num_metric_cols,
                    index=num_metric_cols.index(default_m),
                    key="cmp_metric",
                )
                fig_cmp = px.bar(
                    res_df_all,
                    x="Metode",
                    y=chosen_metric,
                    color="Metode",
                    text=chosen_metric,
                    color_discrete_sequence=["#64748B", "#D97706", "#059669", "#1D4ED8"],
                )
                fig_cmp.update_layout(
                    height=300, showlegend=False, margin=dict(t=15, b=15, l=15, r=15)
                )
                st.plotly_chart(
                    fig_cmp,
                    theme="streamlit",
                    alt=f"Perbandingan {chosen_metric} antar metode seleksi fitur",
                )

        with col_h2:
            with st.container(border=True):
                st.markdown("**Peta fitur terpilih per algoritma**")
                feat_names_all = sim["prep"]["feature_names"]
                mat = pd.DataFrame(
                    0,
                    index=feat_names_all,
                    columns=["GA Murni", "SA Murni", "AHGA-SA (Proposed)"],
                )
                for mname in mat.columns:
                    mat.loc[[feat_names_all[i] for i in sim["selected_indices"][mname]], mname] = 1
                only_sel = st.toggle(
                    "Hanya tampilkan fitur terpilih minimal satu metode",
                    value=True,
                    key="only_sel",
                )
                mat_show = mat[mat.sum(axis=1) > 0] if only_sel and mat.sum().sum() > 0 else mat
                fig_map = px.imshow(
                    mat_show.values,
                    x=mat_show.columns,
                    y=mat_show.index,
                    color_continuous_scale=[[0, "rgba(148,163,184,0.2)"], [1, "#1D4ED8"]],
                    aspect="auto",
                )
                fig_map.update_coloraxes(showscale=False)
                fig_map.update_layout(
                    height=max(300, 18 * len(mat_show) + 60),
                    margin=dict(t=10, b=10, l=10, r=10),
                )
                st.plotly_chart(
                    fig_map,
                    theme="streamlit",
                    alt="Peta biner fitur terpilih oleh GA, SA, dan AHGA-SA",
                )

        with st.container(border=True):
            st.markdown("**Ringkasan perbandingan seleksi fitur (parameter default)**")
            st.dataframe(
                res_df_all,
                hide_index=True,
                column_config={
                    "Reduksi (%)": st.column_config.ProgressColumn(
                        "Reduksi (%)", min_value=0, max_value=100, format="%.1f%%"
                    )
                },
                alt="Tabel perbandingan performa baseline, GA, SA, dan AHGA-SA pada test set",
            )
            st.download_button(
                "Unduh ringkasan seleksi fitur (CSV)",
                data=res_df_all.to_csv(index=False).encode("utf-8"),
                file_name="ringkasan_seleksi_fitur.csv",
                mime="text/csv",
                icon=":material/download:",
            )


# ==============================================================================
# TAB 3: AUTO-BENCHMARK, TUNING HYPERPARAMETER & BUKTI OPTIMASI 2-LAPIS
# ==============================================================================
with tab3:
    if "sim_results" not in st.session_state:
        st.warning(
            "Jalankan optimasi seleksi fitur di Tab 2 terlebih dahulu agar subset fitur tersedia.",
            icon=":material/warning:",
        )
    else:
        sim = st.session_state["sim_results"]
        prep = sim["prep"]
        task_now = sim["task"]

        with st.container(border=True):
            st.markdown("**Panel kontrol eksekusi & optimasi hyperparameter**")
            t3_c1, t3_c2, t3_c3 = st.columns([1.1, 1.1, 1.2])
            with t3_c1:
                subset_choice = st.selectbox(
                    "1. Subset fitur hasil seleksi",
                    [
                        "AHGA-SA (Proposed)",
                        "GA Murni",
                        "SA Murni",
                        "Baseline (Semua Fitur)",
                    ],
                    index=0,
                    key="wb_subset_choice",
                )
                chosen_idx = sim["selected_indices"][subset_choice]
                st.caption(
                    f"Aktif: {len(chosen_idx)} dari {len(prep['feature_names'])} fitur awal."
                )
            with t3_c2:
                avail_models = get_candidate_models(task_now)
                default_m_idx = (
                    avail_models.index(sim["model_name"])
                    if sim["model_name"] in avail_models
                    else 0
                )
                wb_model_name = st.selectbox(
                    "2. Algoritma prediktif",
                    avail_models,
                    index=default_m_idx,
                    key="wb_model_select",
                )
            with t3_c3:
                tuning_mode = (
                    st.segmented_control(
                        "3. Mode penentuan parameter",
                        ["Iterasi otomatis (GridSearchCV)", "Manual interaktif"],
                        default="Iterasi otomatis (GridSearchCV)",
                        key="wb_tuning_mode",
                    )
                    or "Iterasi otomatis (GridSearchCV)"
                )

            spec_info = MODEL_TECHNICAL_SPECS.get(
                wb_model_name, {"jenis": wb_model_name, "detail": ""}
            )
            st.caption(f"**Arsitektur model aktif — {spec_info['jenis']}:** {spec_info['detail']}")

            custom_params: dict[str, Any] = {}
            grid_param_space: dict[str, list[Any]] = {}

            if tuning_mode == "Manual interaktif":
                if "SVC" in wb_model_name or "SVR" in wb_model_name:
                    p1, p2, p3, p4 = st.columns(4)
                    with p1:
                        custom_params["kernel"] = st.selectbox(
                            "Kernel", ["rbf", "poly", "sigmoid", "linear"], index=0
                        )
                    with p2:
                        custom_params["C"] = st.select_slider(
                            "Regularization (C)",
                            options=[0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0],
                            value=1.5 if task_now == "Klasifikasi" else 10.0,
                        )
                    with p3:
                        custom_params["gamma"] = st.selectbox(
                            "Gamma", ["scale", "auto", 0.001, 0.01, 0.05, 0.1, 0.5, 1.0], index=0
                        )
                    with p4:
                        if "SVR" in wb_model_name:
                            custom_params["epsilon"] = st.slider(
                                "Epsilon (eps)", 0.01, 1.0, 0.10, step=0.01
                            )
                elif "XGBoost" in wb_model_name:
                    p1, p2, p3, p4 = st.columns(4)
                    with p1:
                        custom_params["n_estimators"] = st.slider(
                            "n_estimators", 30, 300, 120, step=10
                        )
                    with p2:
                        custom_params["max_depth"] = st.slider("max_depth", 2, 10, 4)
                    with p3:
                        custom_params["learning_rate"] = st.slider(
                            "learning_rate", 0.01, 0.30, 0.08, step=0.01
                        )
                    with p4:
                        custom_params["subsample"] = st.slider(
                            "subsample", 0.5, 1.0, 0.9, step=0.05
                        )
                elif "Random Forest" in wb_model_name:
                    p1, p2, p3 = st.columns(3)
                    with p1:
                        custom_params["n_estimators"] = st.slider(
                            "n_estimators", 30, 300, 120, step=10
                        )
                    with p2:
                        max_d = st.slider("max_depth (0 = tanpa batas)", 0, 20, 0)
                        custom_params["max_depth"] = None if max_d == 0 else max_d
                    with p3:
                        custom_params["min_samples_split"] = st.slider("min_samples_split", 2, 15, 2)
                else:
                    if task_now == "Klasifikasi":
                        custom_params["C"] = st.select_slider(
                            "Inverse regularization (C)",
                            options=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
                            value=1.0,
                        )
                    else:
                        custom_params["alpha"] = st.select_slider(
                            "Ridge penalty (alpha)",
                            options=[0.01, 0.1, 1.0, 5.0, 10.0, 50.0],
                            value=1.0,
                        )
            else:
                g1, g2, g3, g4 = st.columns([0.8, 1.1, 1.1, 1.1])
                with g1:
                    cv_folds = st.slider("K-Fold CV", 3, 10, 5, key="wb_cv_folds")
                if "SVC" in wb_model_name or "SVR" in wb_model_name:
                    with g2:
                        c_grid = st.multiselect(
                            "Kandidat C",
                            [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0],
                            default=[1.0, 5.0, 10.0, 25.0],
                        )
                    with g3:
                        g_grid = st.multiselect(
                            "Kandidat gamma",
                            ["scale", "auto", 0.01, 0.05, 0.1, 0.5],
                            default=["scale", 0.01, 0.05],
                        )
                    with g4:
                        k_grid = st.multiselect(
                            "Kandidat kernel", ["rbf", "poly", "linear"], default=["rbf"]
                        )
                    grid_param_space = {
                        "C": c_grid or [1.0],
                        "gamma": g_grid or ["scale"],
                        "kernel": k_grid or ["rbf"],
                    }
                    if "SVR" in wb_model_name:
                        eps_grid = st.multiselect(
                            "Kandidat epsilon", [0.05, 0.1, 0.2, 0.5], default=[0.05, 0.1]
                        )
                        grid_param_space["epsilon"] = eps_grid or [0.1]
                elif "XGBoost" in wb_model_name:
                    with g2:
                        n_grid = st.multiselect(
                            "Kandidat n_estimators", [50, 80, 100, 120, 150, 200], default=[80, 120, 150]
                        )
                    with g3:
                        d_grid = st.multiselect(
                            "Kandidat max_depth", [3, 4, 5, 6, 8], default=[3, 4, 6]
                        )
                    with g4:
                        lr_grid = st.multiselect(
                            "Kandidat learning_rate", [0.03, 0.05, 0.08, 0.1, 0.2], default=[0.05, 0.08, 0.1]
                        )
                    grid_param_space = {
                        "n_estimators": n_grid or [100],
                        "max_depth": d_grid or [4],
                        "learning_rate": lr_grid or [0.08],
                    }
                elif "Random Forest" in wb_model_name:
                    with g2:
                        n_grid = st.multiselect(
                            "Kandidat n_estimators", [50, 100, 150, 200], default=[80, 150]
                        )
                    with g3:
                        d_grid = st.multiselect(
                            "Kandidat max_depth", [None, 5, 10, 15], default=[None, 10]
                        )
                    grid_param_space = {
                        "n_estimators": n_grid or [100],
                        "max_depth": d_grid or [None],
                    }
                else:
                    with g2:
                        if task_now == "Klasifikasi":
                            c_grid = st.multiselect(
                                "Kandidat C", [0.01, 0.1, 1.0, 10.0, 50.0], default=[0.1, 1.0, 10.0]
                            )
                            grid_param_space = {"C": c_grid or [1.0]}
                        else:
                            a_grid = st.multiselect(
                                "Kandidat alpha", [0.01, 0.1, 1.0, 10.0, 50.0], default=[0.1, 1.0, 10.0]
                            )
                            grid_param_space = {"alpha": a_grid or [1.0]}

                _n_combo = int(np.prod([len(v) for v in grid_param_space.values()])) if grid_param_space else 1
                st.caption(
                    f"Total kombinasi: {_n_combo} × {cv_folds}-fold = {_n_combo * cv_folds} kali pelatihan."
                )

            b_tune, b_bench = st.columns([2, 1])
            with b_tune:
                run_wb_btn = st.button(
                    "Latih & evaluasi model terpilih",
                    type="primary",
                    icon=":material/model_training:",
                    width="stretch",
                    key="run_wb_btn",
                )
            with b_bench:
                run_bench_btn = st.button(
                    "Auto-benchmark 4 model",
                    icon=":material/leaderboard:",
                    width="stretch",
                    key="run_bench_btn",
                )

        if run_bench_btn:
            with st.spinner(f"Membandingkan 4 algoritma pada subset {subset_choice}..."):
                bench_df = benchmark_all_models(prep, chosen_idx, subset_choice, task_now)
                st.session_state["bench_df"] = bench_df

        if "bench_df" in st.session_state:
            with st.container(border=True):
                st.markdown("**Leaderboard auto-benchmark 4 algoritma kandidat**")
                st.dataframe(
                    st.session_state["bench_df"],
                    hide_index=True,
                    alt="Perbandingan performa empat algoritma kandidat pada subset fitur aktif",
                )

        if run_wb_btn:
            with st.spinner(f"Melatih {wb_model_name} pada subset {subset_choice}..."):
                X_tr_sub, y_tr_sub = prep["X_tr_full"][:, chosen_idx], prep["y_tr_full"]
                X_te_sub, y_te_sub = prep["X_test"][:, chosen_idx], prep["y_test"]
                cv_iter_df = None

                if tuning_mode == "Manual interaktif":
                    final_mod = build_custom_model(
                        wb_model_name, task_now, params=custom_params, fast_mode=False
                    )
                    best_params_str = ", ".join([f"{k}={v}" for k, v in custom_params.items()])
                else:
                    base_est = build_custom_model(wb_model_name, task_now, fast_mode=False)
                    scoring_cv = (
                        "f1_macro"
                        if (task_now == "Klasifikasi" and sim["fitness_name"] == "F1-Macro")
                        else (
                            "accuracy"
                            if task_now == "Klasifikasi"
                            else "neg_root_mean_squared_error"
                        )
                    )
                    gs = GridSearchCV(
                        base_est, grid_param_space, cv=cv_folds, scoring=scoring_cv, n_jobs=1
                    )
                    gs.fit(X_tr_sub, y_tr_sub)
                    final_mod = gs.best_estimator_
                    best_params_str = ", ".join([f"{k}={v}" for k, v in gs.best_params_.items()])

                    cv_res = pd.DataFrame(gs.cv_results_)
                    param_cols = [c for c in cv_res.columns if c.startswith("param_")]
                    cv_iter_df = cv_res[
                        param_cols + ["mean_test_score", "std_test_score", "rank_test_score"]
                    ].sort_values("rank_test_score")
                    cv_iter_df.columns = [c.replace("param_", "") for c in param_cols] + [
                        "Mean_CV_Score",
                        "Std_CV",
                        "Peringkat",
                    ]
                    for _pc in [c.replace("param_", "") for c in param_cols]:
                        if cv_iter_df[_pc].dtype == "object":
                            cv_iter_df[_pc] = cv_iter_df[_pc].astype(str)

                # Also evaluate un-tuned baseline (all features) & Layer-1 (selected features, default)
                all_idx = np.arange(len(prep["feature_names"]))
                ab_base = evaluate_model_metrics(
                    build_custom_model(wb_model_name, task_now, fast_mode=False),
                    prep["X_tr_full"],
                    prep["y_tr_full"],
                    prep["X_test"],
                    prep["y_test"],
                    task_now,
                    f"1. Baseline ({wb_model_name}, Semua Fitur)",
                    len(all_idx),
                    len(all_idx),
                )
                ab_layer1 = evaluate_model_metrics(
                    build_custom_model(wb_model_name, task_now, fast_mode=False),
                    X_tr_sub,
                    y_tr_sub,
                    X_te_sub,
                    y_te_sub,
                    task_now,
                    f"2. Layer 1 ({subset_choice}, Default Params)",
                    len(all_idx),
                    len(chosen_idx),
                )

                eval_res = evaluate_model_metrics(
                    final_mod,
                    X_tr_sub,
                    y_tr_sub,
                    X_te_sub,
                    y_te_sub,
                    task_now,
                    f"3. Layer 2 ({wb_model_name} [{subset_choice} + Tuned])",
                    len(all_idx),
                    len(chosen_idx),
                    0.0,
                )
                eval_res["Konfigurasi Parameter"] = best_params_str
                st.session_state["wb_history"].append(eval_res)
                st.session_state["latest_wb"] = {
                    "eval": eval_res,
                    "ablation": [ab_base, ab_layer1, eval_res],
                    "cv_iter": cv_iter_df,
                    "chosen_idx": chosen_idx,
                    "subset_name": subset_choice,
                    "model_name": wb_model_name,
                }

        if "latest_wb" in st.session_state:
            lwb = st.session_state["latest_wb"]
            ev = lwb["eval"]
            ab_list = lwb["ablation"]
            ab_base_m, ab_l1_m, ab_l2_m = ab_list[0], ab_list[1], ab_list[2]

            st.success(
                f"Parameter aktif ({lwb['model_name']}): {ev['Konfigurasi Parameter']}",
                icon=":material/check_circle:",
            )

            # 2-Layer Optimization Ablation KPI Cards
            if task_now == "Klasifikasi":
                d_f1 = float(ab_l2_m["F1-Macro (%)"]) - float(ab_base_m["F1-Macro (%)"])
                d_acc = float(ab_l2_m["Accuracy (%)"]) - float(ab_base_m["Accuracy (%)"])
                with st.grid(4, gap="medium"):
                    st.metric(
                        "Accuracy test (tuned)",
                        f"{ev['Accuracy (%)']}%",
                        delta=f"{d_acc:+.2f}% vs baseline",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "F1-Macro (tuned)",
                        f"{ev['F1-Macro (%)']}%",
                        delta=f"{d_f1:+.2f}% vs baseline",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "MCC (matthews)",
                        f"{ev['MCC']}",
                        delta=f"Baseline: {ab_base_m['MCC']}",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "Fitur & efisiensi",
                        f"{ev['Jumlah Fitur']} (-{ev['Reduksi (%)']}%)",
                        delta=f"Latih {ev['Train Time (ms)']} ms vs {ab_base_m['Train Time (ms)']} ms",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
            else:
                d_r2 = float(ab_l2_m["R2-Score"]) - float(ab_base_m["R2-Score"])
                d_rmse = float(ab_l2_m["RMSE"]) - float(ab_base_m["RMSE"])
                with st.grid(4, gap="medium"):
                    st.metric(
                        "R2 score test (tuned)",
                        f"{ev['R2-Score']}",
                        delta=f"{d_r2:+.4f} vs baseline",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "RMSE test (tuned)",
                        f"{ev['RMSE']}",
                        delta=f"{d_rmse:+.4f} vs baseline",
                        delta_color="inverse",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "AIC / BIC",
                        f"{ev['AIC']} / {ev['BIC']}",
                        delta=f"Baseline AIC: {ab_base_m['AIC']}",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    st.metric(
                        "Fitur & efisiensi",
                        f"{ev['Jumlah Fitur']} (-{ev['Reduksi (%)']}%)",
                        delta=f"Latih {ev['Train Time (ms)']} ms vs {ab_base_m['Train Time (ms)']} ms",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )

            with st.container(border=True):
                st.markdown("**Bukti optimasi dua lapis (Baseline → Seleksi Fitur → Hyperparameter Tuning)**")
                ab_df = pd.DataFrame(
                    [
                        {k: v for k, v in r.items() if not k.startswith("_") and k != "FS Time (ms)"}
                        for r in ab_list
                    ]
                )
                st.dataframe(
                    ab_df,
                    hide_index=True,
                    alt="Tabel ablasi optimasi dua lapis dari baseline ke model tertuning",
                )

            y_true, y_pred = prep["y_test"], ev["_y_pred"]

            @st.fragment
            def render_wb_diagnostics() -> None:
                if task_now == "Regresi":
                    with st.container(border=True):
                        st.markdown(
                            f"**Grafik garis hasil prediksi regresi kontinu: aktual vs prediksi ({lwb['model_name']})**"
                        )
                        sort_mode = (
                            st.segmented_control(
                                "Urutan sumbu-X",
                                ["Urutkan nilai aktual", "Indeks sampel test set"],
                                default="Urutkan nilai aktual",
                                key="reg_sort_mode",
                            )
                            or "Urutkan nilai aktual"
                        )
                        n_show = min(len(y_true), 120)
                        if sort_mode == "Urutkan nilai aktual":
                            order = np.argsort(y_true)
                            y_t_plot, y_p_plot = y_true[order], y_pred[order]
                            x_label = "Sampel test terurut (rendah ke tinggi)"
                        else:
                            y_t_plot, y_p_plot = y_true[:n_show], y_pred[:n_show]
                            x_label = "Indeks observasi held-out test set"

                        fig_line = go.Figure()
                        fig_line.add_trace(
                            go.Scatter(
                                x=np.arange(1, len(y_t_plot) + 1),
                                y=y_t_plot,
                                mode="lines+markers",
                                name="Nilai aktual (y)",
                                line=dict(color="#059669", width=2.4),
                                marker=dict(size=5),
                            )
                        )
                        fig_line.add_trace(
                            go.Scatter(
                                x=np.arange(1, len(y_p_plot) + 1),
                                y=y_p_plot,
                                mode="lines+markers",
                                name=f"Prediksi {lwb['model_name']} (y_hat)",
                                line=dict(color="#1D4ED8", width=2.4),
                                marker=dict(size=5, symbol="diamond"),
                            )
                        )
                        fig_line.update_layout(
                            height=380,
                            xaxis_title=x_label,
                            yaxis_title=f"Target ({target_col})",
                            hovermode="x unified",
                            legend=dict(
                                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                            ),
                            margin=dict(t=30, b=20, l=20, r=20),
                        )
                        fig_line.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
                        st.plotly_chart(
                            fig_line,
                            theme="streamlit",
                            alt=f"Perbandingan nilai aktual dan prediksi {lwb['model_name']} pada test set",
                        )

                    col_r1, col_r2 = st.columns(2, gap="medium")
                    with col_r1:
                        with st.container(border=True):
                            st.markdown(f"**Kurva respons non-linear ({lwb['model_name']}) per fitur**")
                            sel_feat_names = [prep["feature_names"][i] for i in lwb["chosen_idx"]]
                            pdp_feat = st.selectbox(
                                "Pilih fitur X", sel_feat_names, key="pdp_feat_select"
                            )
                            local_pos = sel_feat_names.index(pdp_feat)

                            X_te_sel = prep["X_test"][:, lwb["chosen_idx"]]
                            grid_x = np.linspace(
                                X_te_sel[:, local_pos].min(), X_te_sel[:, local_pos].max(), 80
                            )
                            X_grid_mat = np.tile(np.median(X_te_sel, axis=0), (80, 1))
                            X_grid_mat[:, local_pos] = grid_x
                            curve_y = ev["_model"].predict(X_grid_mat)

                            fig_resp = go.Figure()
                            fig_resp.add_trace(
                                go.Scatter(
                                    x=X_te_sel[:, local_pos],
                                    y=y_true,
                                    mode="markers",
                                    name="Data aktual test",
                                    marker=dict(color="rgba(148, 163, 184, 0.55)", size=6),
                                )
                            )
                            fig_resp.add_trace(
                                go.Scatter(
                                    x=grid_x,
                                    y=curve_y,
                                    mode="lines",
                                    name=f"Kurva respons {lwb['model_name']}",
                                    line=dict(color="#D97706", width=3),
                                )
                            )
                            fig_resp.update_layout(
                                height=310,
                                xaxis_title=f"{pdp_feat} (Z-Score)",
                                yaxis_title=f"Prediksi {target_col}",
                                legend=dict(
                                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                                ),
                                margin=dict(t=25, b=15, l=15, r=15),
                            )
                            st.plotly_chart(
                                fig_resp,
                                theme="streamlit",
                                alt=f"Kurva respons parsial {pdp_feat} terhadap {target_col}",
                            )

                    with col_r2:
                        with st.container(border=True):
                            st.markdown("**Grafik garis galat residual (y - y_hat)**")
                            residuals = y_true - y_pred
                            fig_res = go.Figure()
                            fig_res.add_trace(
                                go.Scatter(
                                    x=np.arange(1, len(residuals) + 1),
                                    y=residuals,
                                    mode="lines+markers",
                                    name="Residual",
                                    line=dict(color="#DC2626", width=1.8),
                                    marker=dict(size=5),
                                )
                            )
                            fig_res.add_hline(y=0, line_dash="dash", line_color="#059669")
                            fig_res.update_layout(
                                height=355,
                                xaxis_title="Observasi test set",
                                yaxis_title="Selisih aktual - prediksi",
                                margin=dict(t=25, b=15, l=15, r=15),
                            )
                            st.plotly_chart(
                                fig_res,
                                theme="streamlit",
                                alt="Grafik galat residual prediksi regresi",
                            )

                    col_r3, col_r4 = st.columns(2, gap="medium")
                    with col_r3:
                        with st.container(border=True):
                            st.markdown("**Scatter aktual vs prediksi (garis ideal y = x)**")
                            lo = float(min(y_true.min(), y_pred.min()))
                            hi = float(max(y_true.max(), y_pred.max()))
                            fig_diag = go.Figure()
                            fig_diag.add_trace(
                                go.Scatter(
                                    x=y_true,
                                    y=y_pred,
                                    mode="markers",
                                    name="Sampel test",
                                    marker=dict(color="#1D4ED8", size=7, opacity=0.65),
                                )
                            )
                            fig_diag.add_trace(
                                go.Scatter(
                                    x=[lo, hi],
                                    y=[lo, hi],
                                    mode="lines",
                                    name="Ideal (y = x)",
                                    line=dict(color="#059669", dash="dash"),
                                )
                            )
                            fig_diag.update_layout(
                                height=320,
                                xaxis_title="Nilai aktual",
                                yaxis_title="Nilai prediksi",
                                legend=dict(
                                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                                ),
                                margin=dict(t=25, b=15, l=15, r=15),
                            )
                            st.plotly_chart(
                                fig_diag,
                                theme="streamlit",
                                alt="Scatter perbandingan aktual terhadap prediksi",
                            )
                    with col_r4:
                        with st.container(border=True):
                            st.markdown("**Distribusi residual**")
                            fig_rh = px.histogram(
                                x=(y_true - y_pred),
                                nbins=30,
                                marginal="box",
                                color_discrete_sequence=["#DC2626"],
                            )
                            fig_rh.update_layout(
                                height=320,
                                xaxis_title="Residual (y - y_hat)",
                                margin=dict(t=25, b=15, l=15, r=15),
                            )
                            st.plotly_chart(
                                fig_rh,
                                theme="streamlit",
                                alt="Distribusi galat residual pada test set",
                            )
                else:
                    col_res1, col_res2 = st.columns([1.0, 1.15], gap="medium")
                    with col_res1:
                        with st.container(border=True):
                            st.markdown("**Confusion matrix (held-out test set)**")
                            cm = confusion_matrix(y_true, y_pred)
                            cm_norm = st.toggle(
                                "Normalisasi per baris (recall)", value=False, key="cm_norm"
                            )
                            cm_show = (
                                (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).round(3)
                                if cm_norm
                                else cm
                            )
                            fig_cm = px.imshow(
                                cm_show,
                                text_auto=True,
                                color_continuous_scale="Blues",
                                labels=dict(x="Prediksi model", y="Label aktual", color="Nilai"),
                            )
                            fig_cm.update_layout(height=320, margin=dict(t=15, b=15, l=15, r=15))
                            st.plotly_chart(
                                fig_cm,
                                theme="streamlit",
                                alt="Confusion matrix hasil klasifikasi pada test set",
                            )

                    with col_res2:
                        with st.container(border=True):
                            st.markdown("**Kurva probabilitas prediksi (80 sampel pertama)**")
                            try:
                                probs = ev["_model"].predict_proba(
                                    prep["X_test"][:, lwb["chosen_idx"]]
                                )
                                prob_pos = probs[:, 1] if probs.shape[1] == 2 else np.max(probs, axis=1)
                                prob_df = pd.DataFrame(
                                    {
                                        "Sampel": np.arange(1, len(prob_pos) + 1),
                                        "Probabilitas": prob_pos,
                                    }
                                )
                                fig_prob = px.line(
                                    prob_df.iloc[:80],
                                    x="Sampel",
                                    y="Probabilitas",
                                    markers=True,
                                    color_discrete_sequence=["#1D4ED8"],
                                )
                                fig_prob.add_hline(y=0.5, line_dash="dash", line_color="#DC2626")
                                fig_prob.update_layout(height=345, margin=dict(t=15, b=15, l=15, r=15))
                                st.plotly_chart(
                                    fig_prob,
                                    theme="streamlit",
                                    alt="Kurva probabilitas prediksi klasifikasi",
                                )
                            except Exception:
                                st.caption("Probabilitas prediksi tidak tersedia untuk konfigurasi ini.")

                    try:
                        _probs_roc = ev["_model"].predict_proba(
                            prep["X_test"][:, lwb["chosen_idx"]]
                        )
                        if _probs_roc.shape[1] == 2:
                            with st.container(border=True):
                                st.markdown("**Kurva ROC (held-out test set)**")
                                fpr, tpr, _ = roc_curve(y_true, _probs_roc[:, 1])
                                fig_roc = go.Figure()
                                fig_roc.add_trace(
                                    go.Scatter(
                                        x=fpr,
                                        y=tpr,
                                        mode="lines",
                                        name="Model",
                                        line=dict(color="#1D4ED8", width=3),
                                        fill="tozeroy",
                                        fillcolor="rgba(29,78,216,0.12)",
                                    )
                                )
                                fig_roc.add_trace(
                                    go.Scatter(
                                        x=[0, 1],
                                        y=[0, 1],
                                        mode="lines",
                                        name="Acak",
                                        line=dict(color="#64748B", dash="dash"),
                                    )
                                )
                                fig_roc.update_layout(
                                    height=320,
                                    xaxis_title="False Positive Rate",
                                    yaxis_title="True Positive Rate",
                                    margin=dict(t=15, b=15, l=15, r=15),
                                )
                                st.plotly_chart(
                                    fig_roc,
                                    theme="streamlit",
                                    alt="Kurva ROC pada held-out test set",
                                )
                    except Exception:
                        pass

            render_wb_diagnostics()

            col_tbl1, col_tbl2 = st.columns([1.0, 1.1], gap="medium")
            with col_tbl1:
                with st.container(border=True):
                    st.markdown("**Perbandingan nilai aktual vs prediksi (test set)**")
                    if task_now == "Regresi":
                        comp_pred_df = pd.DataFrame(
                            {
                                "Aktual (y)": np.round(y_true, 4),
                                "Prediksi (y_hat)": np.round(y_pred, 4),
                                "Galat (y - y_hat)": np.round(y_true - y_pred, 4),
                                "APE (%)": np.round(
                                    np.abs(
                                        (y_true - y_pred)
                                        / np.where(np.abs(y_true) < 1e-9, 1.0, y_true)
                                    )
                                    * 100,
                                    2,
                                ),
                            }
                        )
                    else:
                        le = prep["label_encoder"]
                        act_lbl = le.inverse_transform(y_true) if le is not None else y_true
                        prd_lbl = le.inverse_transform(y_pred) if le is not None else y_pred
                        comp_pred_df = pd.DataFrame(
                            {
                                "Label Aktual": act_lbl,
                                "Label Prediksi": prd_lbl,
                                "Status": np.where(y_true == y_pred, "Tepat", "Meleset"),
                            }
                        )
                        if st.toggle("Hanya prediksi meleset", value=False, key="only_wrong"):
                            comp_pred_df = comp_pred_df[comp_pred_df["Status"] == "Meleset"]
                    st.dataframe(
                        comp_pred_df,
                        height=290,
                        hide_index=True,
                        alt="Tabel perbandingan label aktual dan hasil prediksi pada test set",
                    )
                    st.download_button(
                        "Unduh hasil prediksi test set (CSV)",
                        data=comp_pred_df.to_csv(index=False).encode("utf-8"),
                        file_name="prediksi_test_set.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

            with col_tbl2:
                with st.container(border=True):
                    if lwb["cv_iter"] is not None:
                        st.markdown("**Log iterasi GridSearchCV**")
                        st.dataframe(
                            lwb["cv_iter"],
                            height=290,
                            hide_index=True,
                            alt="Log peringkat kombinasi hyperparameter dari cross-validation",
                        )
                    else:
                        st.markdown("**Riwayat percobaan parameter**")
                        hist_clean = [
                            {
                                k: v
                                for k, v in r.items()
                                if not k.startswith("_") and k != "FS Time (ms)"
                            }
                            for r in st.session_state["wb_history"]
                        ]
                        st.dataframe(
                            pd.DataFrame(hist_clean),
                            height=290,
                            hide_index=True,
                            alt="Riwayat percobaan parameter model",
                        )

            if st.session_state["wb_history"]:
                with st.container(border=True):
                    st.markdown("**Riwayat eksperimen model**")
                    hist_clean = [
                        {
                            k: v
                            for k, v in r.items()
                            if not k.startswith("_") and k != "FS Time (ms)"
                        }
                        for r in st.session_state["wb_history"]
                    ]
                    df_hist = pd.DataFrame(hist_clean)
                    st.dataframe(
                        df_hist,
                        hide_index=True,
                        alt="Tabel lengkap riwayat eksperimen dan tuning model",
                    )

                    if len(df_hist) > 1:
                        trend_metric = "F1-Macro (%)" if task_now == "Klasifikasi" else "R2-Score"
                        if trend_metric in df_hist.columns:
                            _h = df_hist.copy()
                            _h["Percobaan"] = np.arange(1, len(_h) + 1)
                            fig_hist = px.line(
                                _h,
                                x="Percobaan",
                                y=trend_metric,
                                markers=True,
                                hover_data=["Metode", "Konfigurasi Parameter"],
                                color_discrete_sequence=["#1D4ED8"],
                            )
                            fig_hist.update_layout(height=250, margin=dict(t=15, b=15, l=15, r=15))
                            st.plotly_chart(
                                fig_hist,
                                theme="streamlit",
                                alt="Tren metrik performa sepanjang eksperimen tuning",
                            )

                    c_dl, c_clr = st.columns([3, 1])
                    with c_dl:
                        st.download_button(
                            "Unduh riwayat tuning & evaluasi (CSV)",
                            data=df_hist.to_csv(index=False).encode("utf-8"),
                            file_name="hasil_tuning_model_ahga_sa.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            width="stretch",
                        )
                    with c_clr:
                        if st.button(
                            "Bersihkan riwayat",
                            icon=":material/delete:",
                            width="stretch",
                            key="clear_hist_btn",
                        ):
                            st.session_state["wb_history"] = []
                            st.session_state.pop("latest_wb", None)
                            st.rerun()


# ==============================================================================
# TAB 4: INTERPRETABILITAS, SIMULASI PREDIKSI, BATCH INFERENCE & EKSPOR PIPELINE
# ==============================================================================
with tab4:
    if "sim_results" not in st.session_state:
        st.warning(
            "Jalankan optimasi seleksi fitur pada Tab 2 terlebih dahulu.",
            icon=":material/warning:",
        )
    else:
        sim = st.session_state["sim_results"]
        prep = sim["prep"]
        lwb_active = st.session_state.get("latest_wb")

        if lwb_active is not None:
            active_idx = lwb_active["chosen_idx"]
            active_model = lwb_active["eval"]["_model"]
            active_m_name = lwb_active["model_name"]
            active_sub_name = lwb_active["subset_name"]
            active_metrics = lwb_active["eval"]
        else:
            active_idx = sim["selected_indices"]["AHGA-SA (Proposed)"]
            active_model = sim["results"][-1]["_model"]
            active_m_name = sim["model_name"]
            active_sub_name = "AHGA-SA (Proposed)"
            active_metrics = sim["results"][-1]

        selected_names = [prep["feature_names"][i] for i in active_idx]

        # Fragment keeps simulation & batch inference snappy without re-running SHAP
        @st.fragment
        def render_simulator_and_deployment() -> None:
            with st.container(border=True):
                st.markdown(
                    f"**Simulasi prediksi interaktif menggunakan {len(selected_names)} fitur terpilih ({active_m_name})**"
                )
                raw_df_ref: pd.DataFrame = prep["X_raw_df"]
                cat_cats: dict[str, list[str]] = prep["cat_categories"]
                user_inputs: dict[str, Any] = {}

                def _reset_inputs() -> None:
                    for _f in selected_names:
                        if _f in cat_cats:
                            st.session_state[f"sim_in_{_f}"] = cat_cats[_f][0]
                        else:
                            col_s = pd.to_numeric(raw_df_ref[_f], errors="coerce")
                            st.session_state[f"sim_in_{_f}"] = round(float(col_s.median()), 3)

                n_cols = min(4, max(1, len(selected_names)))
                input_cols = st.columns(n_cols)
                for idx_pos, f_name in enumerate(selected_names):
                    col_obj = input_cols[idx_pos % n_cols]
                    with col_obj:
                        if f_name in cat_cats:
                            opts = cat_cats[f_name]
                            user_inputs[f_name] = st.selectbox(
                                f"{f_name}", opts, key=f"sim_in_{f_name}"
                            )
                        else:
                            col_num = pd.to_numeric(raw_df_ref[f_name], errors="coerce")
                            med_val = float(col_num.median())
                            min_val = float(col_num.min())
                            max_val = float(col_num.max())
                            user_inputs[f_name] = st.number_input(
                                f"{f_name}",
                                value=round(med_val, 3),
                                min_value=round(min_val - abs(min_val) * 0.5 - 1e-3, 3),
                                max_value=round(max_val + abs(max_val) * 0.5 + 1e-3, 3),
                                key=f"sim_in_{f_name}",
                            )

                b1, b2 = st.columns([3, 1])
                with b1:
                    do_predict = st.button(
                        "Hitung prediksi target (y)",
                        type="primary",
                        icon=":material/calculate:",
                        width="stretch",
                        key="do_predict_btn",
                    )
                with b2:
                    st.button(
                        "Reset ke median",
                        on_click=_reset_inputs,
                        icon=":material/restart_alt:",
                        width="stretch",
                        key="reset_inputs_btn",
                    )

                if do_predict:
                    full_row: dict[str, Any] = {}
                    for col_name in prep["feature_names"]:
                        if col_name in cat_cats:
                            full_row[col_name] = cat_cats[col_name][0]
                        else:
                            full_row[col_name] = float(
                                pd.to_numeric(raw_df_ref[col_name], errors="coerce").median()
                            )
                    full_row.update(user_inputs)
                    row_df = pd.DataFrame([full_row])
                    row_scaled = transform_new_dataframe(row_df, prep)
                    pred_out = active_model.predict(row_scaled[:, active_idx])[0]

                    if sim["task"] == "Regresi":
                        st.success(
                            f"Hasil prediksi kontinu (`{target_col}`): **{pred_out:.4f}**",
                            icon=":material/check_circle:",
                        )
                        _ytr = prep["y_tr_full"]
                        st.caption(
                            f"Pembanding rata-rata latih = {np.mean(_ytr):.4f} "
                            f"(selisih {pred_out - np.mean(_ytr):+.4f})."
                        )
                    else:
                        le = prep["label_encoder"]
                        lbl_out = (
                            le.inverse_transform([int(pred_out)])[0]
                            if le is not None
                            else pred_out
                        )
                        st.success(
                            f"Hasil prediksi kelas (`{target_col}`): **{lbl_out}**",
                            icon=":material/check_circle:",
                        )
                        try:
                            _pp = active_model.predict_proba(row_scaled[:, active_idx])[0]
                            _cls = (
                                le.inverse_transform(np.arange(len(_pp)))
                                if le is not None
                                else np.arange(len(_pp))
                            )
                            fig_pp = px.bar(
                                x=_pp * 100,
                                y=[str(c) for c in _cls],
                                orientation="h",
                                labels={"x": "Probabilitas (%)", "y": "Kelas"},
                                text=[f"{p * 100:.1f}%" for p in _pp],
                                color_discrete_sequence=["#1D4ED8"],
                            )
                            fig_pp.update_layout(
                                height=60 + 55 * len(_pp), margin=dict(t=10, b=10, l=10, r=10)
                            )
                            st.plotly_chart(
                                fig_pp,
                                theme="streamlit",
                                alt="Distribusi probabilitas kelas hasil prediksi simulasi",
                            )
                        except Exception:
                            pass

            c_batch, c_export = st.columns([1.3, 1.0], gap="medium")
            with c_batch:
                with st.container(border=True):
                    st.markdown("**Prediksi batch (unggah CSV baru)**")
                    batch_file = st.file_uploader(
                        "Unggah CSV sampel baru (tanpa kolom target wajib)",
                        type=["csv"],
                        key="batch_csv_uploader",
                    )
                    if batch_file is not None:
                        df_new = _read_uploaded_csv(batch_file)
                        X_new_s = transform_new_dataframe(df_new, prep)
                        preds_new = active_model.predict(X_new_s[:, active_idx])
                        out_df = df_new.copy()
                        if sim["task"] == "Klasifikasi" and prep["label_encoder"] is not None:
                            out_df[f"Prediksi_{target_col}"] = prep["label_encoder"].inverse_transform(
                                preds_new.astype(int)
                            )
                            try:
                                probs_new = active_model.predict_proba(X_new_s[:, active_idx])
                                out_df["Confidence (%)"] = np.round(np.max(probs_new, axis=1) * 100, 2)
                            except Exception:
                                pass
                        else:
                            out_df[f"Prediksi_{target_col}"] = np.round(preds_new, 4)

                        st.dataframe(
                            out_df.head(20),
                            height=210,
                            hide_index=True,
                            alt="Pratinjau hasil prediksi batch pada file CSV baru",
                        )
                        st.download_button(
                            "Unduh hasil prediksi batch (CSV)",
                            data=out_df.to_csv(index=False).encode("utf-8"),
                            file_name="hasil_prediksi_batch.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            width="stretch",
                        )
                    else:
                        st.caption(
                            "Unggah file CSV dengan nama kolom prediktor yang sesuai untuk inferensi massal."
                        )

            with c_export:
                with st.container(border=True):
                    st.markdown("**Ekspor model & laporan optimasi**")
                    st.caption(
                        f"Bundel berisi encoder, imputer, scaler, {len(selected_names)} fitur "
                        f"terpilih ({active_sub_name}), dan model `{active_m_name}`."
                    )
                    pipe_bytes = export_pipeline_bytes(
                        prep,
                        active_idx,
                        active_model,
                        active_m_name,
                        active_sub_name,
                        sim["task"],
                        target_col,
                        active_metrics,
                    )
                    st.download_button(
                        "Unduh pipeline model (.joblib)",
                        data=pipe_bytes,
                        file_name="ahga_sa_pipeline.joblib",
                        mime="application/octet-stream",
                        icon=":material/save:",
                        width="stretch",
                    )
                    report_md = _build_optimization_report_md(
                        target_col, sim["task"], sim, lwb_active
                    )
                    st.download_button(
                        "Unduh laporan optimasi (.md)",
                        data=report_md.encode("utf-8"),
                        file_name="laporan_optimasi_ahga_sa.md",
                        mime="text/markdown",
                        icon=":material/description:",
                        width="stretch",
                    )

        render_simulator_and_deployment()

        col_list, col_shap = st.columns([1.0, 1.45], gap="medium")
        with col_list:
            with st.container(border=True):
                st.markdown(f"**Daftar {len(selected_names)} fitur terpilih ({active_sub_name})**")
                feat_table = pd.DataFrame(
                    {
                        "No.": range(1, len(selected_names) + 1),
                        "Variabel Terpilih": selected_names,
                        "Status": ["Terpilih (Bit = 1)"] * len(selected_names),
                    }
                )
                st.dataframe(
                    feat_table,
                    hide_index=True,
                    height=280,
                    alt="Daftar variabel terpilih hasil optimasi metaheuristik",
                )
                st.download_button(
                    "Unduh daftar fitur terpilih (CSV)",
                    data=feat_table.to_csv(index=False).encode("utf-8"),
                    file_name="fitur_terpilih.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )

                st.markdown("**Perbandingan subset antar-algoritma seleksi**")
                for m_name, m_idx in sim["selected_indices"].items():
                    if m_name != "Baseline (Semua Fitur)":
                        m_feats = [prep["feature_names"][i] for i in m_idx]
                        with st.expander(f"{m_name} ({len(m_feats)} fitur)"):
                            st.write(", ".join(m_feats))

        with col_shap:
            with st.container(border=True):
                st.markdown(f"**Dominasi kontribusi fitur pada {active_m_name}**")
                X_te_sel = prep["X_test"][:, active_idx]
                X_tr_sel = prep["X_tr_full"][:, active_idx]
                y_te_sel = prep["y_test"]
                subset_sig = f"{active_m_name}|{active_sub_name}|{len(selected_names)}|{active_metrics.get('Konfigurasi Parameter', 'def')}"

                with st.spinner("Menghitung atribusi kontribusi fitur..."):
                    attr_res = cached_attribution(
                        active_model,
                        active_m_name,
                        sim["task"],
                        X_tr_sel,
                        X_te_sel,
                        y_te_sel,
                        tuple(selected_names),
                        subset_sig,
                    )

                dom_df = attr_res["summary_df"]
                st.caption(f"Metode atribusi: **{attr_res['method']}** pada held-out test set.")

                top_n = (
                    st.slider(
                        "Tampilkan top-N fitur",
                        3,
                        max(3, len(dom_df)),
                        min(15, max(3, len(dom_df))),
                        key="topn_attr",
                    )
                    if len(dom_df) > 3
                    else len(dom_df)
                )
                dom_plot = dom_df.tail(top_n)

                fig_dom = px.bar(
                    dom_plot,
                    x="Kontribusi (%)",
                    y="Fitur",
                    orientation="h",
                    text=dom_plot["Kontribusi (%)"].round(1).astype(str) + "%",
                    title=f"Peringkat dominasi fitur ({attr_res['method']} %)",
                    color="Kontribusi (%)",
                    color_continuous_scale="Blues",
                )
                fig_dom.update_layout(height=340, showlegend=False, margin=dict(t=35, b=15, l=15, r=15))
                st.plotly_chart(
                    fig_dom,
                    theme="streamlit",
                    alt=f"Peringkat dominasi fitur menurut {attr_res['method']}",
                )

                impact_df = attr_res.get("impact_df")
                if impact_df is not None and not impact_df.empty:
                    top_names = dom_plot["Fitur"].tolist()
                    imp_sub = impact_df[impact_df["Fitur"].isin(top_names)].copy()
                    rng_jit = np.random.default_rng(42)
                    y_map = {fn: idx for idx, fn in enumerate(top_names)}
                    imp_sub["_y_pos"] = imp_sub["Fitur"].map(y_map) + rng_jit.uniform(
                        -0.22, 0.22, size=len(imp_sub)
                    )
                    fig_bee = px.scatter(
                        imp_sub,
                        x="SHAP Value",
                        y="_y_pos",
                        color="Nilai Fitur (Ternormalisasi)",
                        color_continuous_scale="RdBu_r",
                        hover_data={"Fitur": True, "SHAP Value": ":.4f", "Nilai Z-Score": ":.2f", "_y_pos": False},
                        title="Distribusi dampak nilai fitur (interaktif SHAP impact)",
                    )
                    fig_bee.add_vline(x=0, line_dash="dash", line_color="#64748B")
                    fig_bee.update_yaxes(
                        tickmode="array",
                        tickvals=list(range(len(top_names))),
                        ticktext=top_names,
                        title="",
                    )
                    fig_bee.update_traces(marker=dict(size=7, opacity=0.8))
                    fig_bee.update_layout(
                        height=max(280, 28 * len(top_names) + 80),
                        margin=dict(t=35, b=15, l=15, r=15),
                    )
                    st.plotly_chart(
                        fig_bee,
                        theme="streamlit",
                        alt="Distribusi arah dampak nilai fitur SHAP terhadap prediksi model",
                    )

# ==============================================================================
# UPDATE LIVE STATUS BADGES AT TOP OF PAGE
# ==============================================================================
has_fs = "sim_results" in st.session_state
has_wb = "latest_wb" in st.session_state
with badge_slot.container(horizontal=True):
    st.badge("1. Data siap dieksplorasi", icon=":material/check_circle:", color="green")
    st.badge(
        "2. Seleksi fitur selesai" if has_fs else "2. Seleksi fitur belum dijalankan",
        icon=":material/check_circle:" if has_fs else ":material/radio_button_unchecked:",
        color="green" if has_fs else "gray",
    )
    st.badge(
        "3. Model sudah dituning" if has_wb else "3. Model belum dituning",
        icon=":material/check_circle:" if has_wb else ":material/radio_button_unchecked:",
        color="green" if has_wb else "gray",
    )
    st.badge(
        "4. Simulasi & ekspor siap" if has_fs else "4. Simulasi terkunci",
        icon=":material/check_circle:" if has_fs else ":material/lock:",
        color="green" if has_fs else "gray",
    )
