"""Core ML, zero-leakage preprocessing, and AHGA-SA optimization engine."""

from __future__ import annotations

import io
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


BUILTIN_DATASETS: list[str] = [
    "1. Kesehatan / IoMT (Klasifikasi Anomali)",
    "2. Keuangan / Risiko Kredit (Klasifikasi)",
    "3. Industri Manufaktur Kimia (Regresi Non-Linear)",
    "4. Energi & Lingkungan Bangunan (Regresi Non-Linear)",
    "5. Diagnostik Kanker Payudara Wisconsin (Real Benchmark)",
]

MODEL_TECHNICAL_SPECS: dict[str, dict[str, str]] = {
    "SVR (Kernel RBF)": {
        "jenis": "Support Vector Regression (SVR) — Regresi Non-Linear Multivariat Kernel RBF",
        "detail": (
            "Memetakan kombinasi seluruh prediktor terpilih ke ruang berdimensi tinggi menggunakan "
            "kernel Radial Basis Function (RBF) dan tabung toleransi epsilon-insensitive. "
            "Mampu menangkap kurva melengkung, interaksi antar-variabel, serta tahan terhadap multikolinearitas dan pencilan."
        ),
    },
    "XGBoost Regressor": {
        "jenis": "Extreme Gradient Boosting (XGBoost) Regressor — Regresi Ensemble Non-Linear",
        "detail": (
            "Membangun rangkaian pohon regresi secara sekuensial dengan regularisasi L1/L2 untuk "
            "mengoreksi galat residual tahap sebelumnya dan memodelkan interaksi non-linear kompleks."
        ),
    },
    "Random Forest Regressor": {
        "jenis": "Random Forest Regressor — Regresi Bagging Ensemble Non-Linear",
        "detail": (
            "Menggabungkan rata-rata prediksi dari banyak pohon keputusan bootstrap acak untuk "
            "menekan varians dan menangkap hubungan non-linear."
        ),
    },
    "Ridge Regression": {
        "jenis": "Ridge Regression (L2-Regularized) — Regresi Multivariat Terregularisasi",
        "detail": (
            "Regresi linier berganda dengan penalti L2 pada koefisien untuk menstabilkan estimasi "
            "saat terdapat korelasi antar-variabel prediktor."
        ),
    },
    "SVC (Kernel RBF)": {
        "jenis": "Support Vector Classification (SVC) — Klasifikasi Non-Linear Kernel RBF",
        "detail": (
            "Pengklasifikasi ber-margin maksimum yang memisahkan kelas menggunakan hyperplane "
            "non-linear pada ruang pemetaan kernel Radial Basis Function (RBF)."
        ),
    },
    "XGBoost Classifier": {
        "jenis": "Extreme Gradient Boosting (XGBoost) Classifier — Klasifikasi Ensemble Terregularisasi",
        "detail": (
            "Pengklasifikasi gradient boosted trees dengan fungsi objektif log-loss dan regularisasi "
            "L1/L2 untuk menangani interaksi fitur berdimensi tinggi."
        ),
    },
    "Random Forest Classifier": {
        "jenis": "Random Forest Classifier — Klasifikasi Bagging Ensemble",
        "detail": (
            "Pengklasifikasi ensemble berbasis pemungutan suara mayoritas dari sekumpulan pohon keputusan teracak."
        ),
    },
    "Logistic Regression": {
        "jenis": "L2-Regularized Logistic Regression — Klasifikasi Probabilistik",
        "detail": "Model klasifikasi probabilistik berbasis fungsi sigmoid dengan regularisasi L2.",
    },
}


def get_candidate_models(task: str) -> list[str]:
    """Return ordered list of supported models for the given supervised task."""
    if task == "Klasifikasi":
        return [
            "XGBoost Classifier",
            "SVC (Kernel RBF)",
            "Random Forest Classifier",
            "Logistic Regression",
        ]
    return [
        "SVR (Kernel RBF)",
        "XGBoost Regressor",
        "Random Forest Regressor",
        "Ridge Regression",
    ]


def generate_builtin_dataset(name: str) -> pd.DataFrame:
    """Load or synthesize one of the five cross-domain benchmark datasets."""
    if name == BUILTIN_DATASETS[0]:
        X, y = make_classification(
            n_samples=600,
            n_features=22,
            n_informative=7,
            n_redundant=8,
            n_repeated=2,
            weights=[0.84, 0.16],
            flip_y=0.02,
            random_state=42,
        )
        cols = [
            "Heart_Rate", "Pulse_Rate", "Resp_Rate", "SYS_BP", "DIA_BP", "SpO2",
            "Body_Temp", "ST_Segment", "DIntPkt", "SIntPkt", "SrcJitter", "DstJitter",
            "SrcLoad", "DstLoad", "Durasi_Sesi", "Rate_Paket", "Tot_Bytes",
            "Noise_Sensor_1", "Noise_Sensor_2", "Noise_Sensor_3", "Redundant_HR", "Redundant_BP",
        ]
        df = pd.DataFrame(X, columns=cols)
        df["Heart_Rate"] = np.round(75 + df["Heart_Rate"] * 12, 1)
        df["SpO2"] = np.clip(np.round(97 + df["SpO2"] * 1.5, 1), 85, 100)
        df["Body_Temp"] = np.round(36.8 + df["Body_Temp"] * 0.5, 2)
        df["Status_Anomali"] = y
        return df

    if name == BUILTIN_DATASETS[1]:
        X, y = make_classification(
            n_samples=800,
            n_features=20,
            n_informative=6,
            n_redundant=7,
            n_repeated=2,
            weights=[0.75, 0.25],
            flip_y=0.03,
            random_state=101,
        )
        cols = [
            "Rasio_Hutang_Pendapatan", "Skor_Riwayat_Kredit", "Utilisasi_Limit",
            "Jumlah_Tunggakan", "Lama_Bekerja_Tahun", "Pendapatan_Bulanan",
            "Saldo_Tabungan", "Frekuensi_Transaksi", "Rasio_Cicilan", "Usia_Pemohon",
            "Jumlah_Tanggungan", "Pinjaman_Aktif", "Variabilitas_Arus_Kas",
            "Indikator_A", "Indikator_B", "Indikator_C", "Noise_Fin_1", "Noise_Fin_2",
            "Redundant_Rasio", "Redundant_Skor",
        ]
        df = pd.DataFrame(X, columns=cols)
        df["Usia_Pemohon"] = np.clip(np.round(35 + df["Usia_Pemohon"] * 8, 0), 21, 65)
        df["Status_Gagal_Bayar"] = y
        return df

    if name == BUILTIN_DATASETS[2]:
        X, y = make_regression(
            n_samples=500, n_features=24, n_informative=8, noise=12.5, random_state=202
        )
        y = y + 18.0 * np.sin(X[:, 0]) + 10.0 * (X[:, 1] ** 2)
        cols = [
            "Suhu_Reaktor_C", "Tekanan_Bar", "Laju_Alir_Katalis", "Konsentrasi_Reaktan",
            "Waktu_Tinggal_Menit", "Kecepatan_Pengaduk_RPM", "pH_Larutan", "Viskositas_cP",
            "Kelembaban_Ruang", "Daya_Pemanas_kW", "Rasio_Refluks", "Laju_Pendinginan",
            "Indeks_Kemurnian_Bahan", "Getaran_Mesin_mm", "Sensor_Cadangan_1",
            "Sensor_Cadangan_2", "Sensor_Cadangan_3", "Noise_Proses_1", "Noise_Proses_2",
            "Noise_Proses_3", "Noise_Proses_4", "Korelasi_Suhu", "Korelasi_Tekanan", "Korelasi_Alir",
        ]
        df = pd.DataFrame(X, columns=cols)
        df["Suhu_Reaktor_C"] = np.round(180 + df["Suhu_Reaktor_C"] * 15, 2)
        df["Tekanan_Bar"] = np.round(np.abs(4.5 + df["Tekanan_Bar"] * 1.2), 2)
        df["Yield_Produk_Persen"] = np.round(75 + (y - y.mean()) / y.std() * 8.5, 3)
        return df

    if name == BUILTIN_DATASETS[3]:
        X, y = make_regression(
            n_samples=650, n_features=18, n_informative=6, noise=8.0, random_state=303
        )
        y = y + 14.0 * np.cos(X[:, 0] * 1.5) + 7.5 * np.abs(X[:, 2])
        cols = [
            "Luas_Lantai_m2", "Tinggi_Atap_m", "Luas_Kaca_Fasad", "Orientasi_Bangunan",
            "Suhu_Luar_C", "Kelembaban_Udara_Persen", "Radiasi_Matahari_Wm2",
            "Kecepatan_Angin_ms", "Okupansi_Orang", "Efisiensi_HVAC", "Isolasi_Dinding",
            "Jam_Operasional", "Faktor_Bayangan", "Noise_Cuaca_1", "Noise_Cuaca_2",
            "Noise_Sensor_A", "Redundant_Luas", "Redundant_Suhu",
        ]
        df = pd.DataFrame(X, columns=cols)
        df["Konsumsi_Energi_kWh"] = np.round(np.abs(240 + (y - y.mean()) / y.std() * 55), 2)
        return df

    # 5. Real-world benchmark matching `data.csv` in the methodology PDF
    cancer = load_breast_cancer(as_frame=True)
    df = cancer.frame.copy()
    df["diagnosis"] = df["target"].map({0: "M", 1: "B"})
    df = df.drop(columns=["target"])
    return df


def suggest_id_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Suggest likely ID or empty index columns that should be excluded from modeling."""
    suggestions: list[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        low = col.strip().lower()
        if low in {"id", "unnamed: 0", "index", "no", "row_id", "sample_id"}:
            suggestions.append(col)
    return suggestions


def analyze_and_recommend(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    """Diagnose supervised task structure, data health, multicollinearity, and best model."""
    y = df[target_col].dropna()
    X_df = df.drop(columns=[target_col])
    X_num = X_df.select_dtypes(include=[np.number])
    n_samples, n_features = len(df), X_df.shape[1]
    n_num = X_num.shape[1]
    n_cat = n_features - n_num
    n_unique = int(y.nunique())
    missing_pct = float(df.isna().mean().mean() * 100)

    high_corr_pairs = 0
    top_target_corrs: list[str] = []
    if n_num > 1:
        corr_mat = X_num.corr().abs()
        upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
        high_corr_pairs = int((upper > 0.8).sum().sum())

    # Penentuan tugas otomatis: klasifikasi jika target kategorik/boolean atau integer <= 15 kelas
    is_categorical_target = (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
        or (np.issubdtype(y.dtype, np.integer) and n_unique <= 15)
    )

    if is_categorical_target:
        task = "Klasifikasi"
        y_enc = LabelEncoder().fit_transform(y.astype(str))
        if n_num > 0:
            corrs = X_num.loc[y.index].apply(
                lambda col: abs(np.corrcoef(col.fillna(col.median()), y_enc)[0, 1])
                if col.std(skipna=True) > 0
                else 0.0
            )
            top_target_corrs = corrs.dropna().sort_values(ascending=False).head(3).index.tolist()

        vc = y.value_counts(normalize=True)
        min_ratio = float(vc.min()) if len(vc) > 0 else 1.0
        is_imbalanced = min_ratio < 0.25

        if n_samples < 500 and n_features <= 22:
            rec_model, alt_model = "SVC (Kernel RBF)", "XGBoost Classifier"
            reason = (
                f"Ukuran sampel ringkas hingga menengah (n={n_samples}, p={n_features}). "
                "SVC kernel RBF membentuk batas keputusan non-linear ber-margin lebar yang "
                "akurat setelah C dan gamma dioptimalkan."
            )
        else:
            rec_model, alt_model = "XGBoost Classifier", "SVC (Kernel RBF)"
            reason = (
                f"Dataset memiliki n={n_samples} observasi, p={n_features} fitur, dan "
                f"{high_corr_pairs} pasangan fitur berkorelasi tinggi (|r|>0.8). XGBoost dengan "
                "regularisasi L1/L2 efektif menangani interaksi non-linear dan multikolinearitas."
            )

        rec_fitness = "F1-Macro" if is_imbalanced else "Accuracy"
        imbalance_note = (
            "Imbalanced — disarankan metrik F1-Macro"
            if is_imbalanced
            else "Relatif seimbang"
        )
        diag_summary = (
            f"Supervised Klasifikasi ({n_unique} kelas) | Rasio kelas minoritas {min_ratio:.1%} ({imbalance_note})."
        )
    else:
        task = "Regresi"
        y_num = pd.to_numeric(y, errors="coerce").dropna()
        if n_num > 0 and len(y_num) > 1:
            corrs = X_num.loc[y_num.index].apply(
                lambda col: abs(np.corrcoef(col.fillna(col.median()), y_num)[0, 1])
                if col.std(skipna=True) > 0
                else 0.0
            )
            top_target_corrs = corrs.dropna().sort_values(ascending=False).head(3).index.tolist()

        skewness = float(y_num.skew()) if len(y_num) > 2 else 0.0
        if n_samples < 550 or high_corr_pairs >= 3:
            rec_model, alt_model = "SVR (Kernel RBF)", "XGBoost Regressor"
            reason = (
                f"Target kontinu (rentang {y_num.min():.2f} s.d. {y_num.max():.2f}, skewness={skewness:.2f}) "
                f"dengan {high_corr_pairs} pasangan fitur multikolinear (|r|>0.8). "
                "SVR Kernel RBF memetakan kurva non-linear multivariat secara simultan tanpa asumsi linieritas."
            )
        else:
            rec_model, alt_model = "XGBoost Regressor", "SVR (Kernel RBF)"
            reason = (
                f"Target kontinu (n={n_samples}, p={n_features}, skewness={skewness:.2f}). "
                "XGBoost Regressor menangkap interaksi non-linear kompleks antar-prediktor kontinu dengan regularisasi."
            )

        rec_fitness = "Neg-RMSE"
        diag_summary = (
            f"Supervised Regresi (Target kontinu: {y_num.min():.2f} s.d. {y_num.max():.2f}, skewness={skewness:.2f})."
        )

    return {
        "task": task,
        "n_samples": n_samples,
        "n_features": n_features,
        "n_num": n_num,
        "n_cat": n_cat,
        "missing_pct": missing_pct,
        "high_corr_pairs": high_corr_pairs,
        "top_target_corrs": top_target_corrs,
        "rec_model": rec_model,
        "alt_model": alt_model,
        "rec_fitness": rec_fitness,
        "diag_summary": diag_summary,
        "reason": reason,
        "rec_preselect": n_features > 12,
        "rec_pre_est": 15 if n_features <= 40 else 10,
    }


def target_correlation_table(
    df: pd.DataFrame, target_col: str, drop_cols: list[str], task: str
) -> pd.DataFrame:
    """Compute |r| between each numeric predictor and the target for EDA only."""
    work = df.drop(columns=drop_cols, errors="ignore").dropna(subset=[target_col])
    X_num = work.drop(columns=[target_col]).select_dtypes(include=[np.number])
    if X_num.shape[1] == 0 or len(work) < 2:
        return pd.DataFrame(columns=["Fitur", "Korelasi |r|", "Korelasi (r)"])
    if task == "Klasifikasi":
        y_vec = LabelEncoder().fit_transform(work[target_col].astype(str))
    else:
        y_vec = pd.to_numeric(work[target_col], errors="coerce").fillna(0).values
    rows = []
    for c in X_num.columns:
        col = X_num[c].fillna(X_num[c].median())
        r = 0.0 if col.std() == 0 or np.std(y_vec) == 0 else float(np.corrcoef(col, y_vec)[0, 1])
        if np.isnan(r):
            r = 0.0
        rows.append({"Fitur": c, "Korelasi |r|": abs(r), "Korelasi (r)": r})
    return pd.DataFrame(rows).sort_values("Korelasi |r|", ascending=False).reset_index(drop=True)


def _fit_transform_features(
    X_tr_df: pd.DataFrame,
    X_te_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, OrdinalEncoder | None, SimpleImputer, StandardScaler]:
    """Fit encoders, median imputer, and scaler strictly on training split."""
    tr_df = X_tr_df.copy()
    te_df = X_te_df.copy()

    cat_encoder: OrdinalEncoder | None = None
    if cat_cols:
        # Fit encoder hanya pada data latih; kategori tak dikenal di test/inferensi dipetakan ke -1
        cat_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        tr_df[cat_cols] = cat_encoder.fit_transform(tr_df[cat_cols].astype(str))
        te_df[cat_cols] = cat_encoder.transform(te_df[cat_cols].astype(str))

    for col in num_cols:
        tr_df[col] = pd.to_numeric(tr_df[col], errors="coerce")
        te_df[col] = pd.to_numeric(te_df[col], errors="coerce")

    tr_vals = tr_df.replace([np.inf, -np.inf], np.nan).values.astype(float)
    te_vals = te_df.replace([np.inf, -np.inf], np.nan).values.astype(float)

    # Imputasi median dan Z-score scaling di-fit strictly pada partisi latih (anti-leakage)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(imputer.fit_transform(tr_vals))
    X_te_s = scaler.transform(imputer.transform(te_vals))
    return X_tr_s, X_te_s, cat_encoder, imputer, scaler


def preprocess_dataset(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: list[str],
    task: str,
    random_state: int = 10,
) -> dict[str, Any]:
    """Zero-leakage 3-tier split (64% internal train, 16% val, 20% held-out test)."""
    work_df = df.drop(columns=drop_cols, errors="ignore").copy().dropna(subset=[target_col])
    if task == "Regresi":
        work_df[target_col] = pd.to_numeric(work_df[target_col], errors="coerce")
        work_df = work_df.dropna(subset=[target_col])

    y_raw = work_df[target_col]
    X_raw_df = work_df.drop(columns=[target_col]).copy()

    # Drop completely empty columns to keep imputer consistent
    valid_cols = [c for c in X_raw_df.columns if not X_raw_df[c].isna().all()]
    X_raw_df = X_raw_df[valid_cols]

    cat_cols = [
        c for c in X_raw_df.columns
        if X_raw_df[c].dtype == "object" or str(X_raw_df[c].dtype) == "category" or X_raw_df[c].dtype == "bool"
    ]
    num_cols = [c for c in X_raw_df.columns if c not in cat_cols]
    feature_names = list(X_raw_df.columns)

    if task == "Klasifikasi":
        label_encoder: LabelEncoder | None = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        can_stratify = pd.Series(y).value_counts().min() >= 3
        strat_outer = y if can_stratify else None
    else:
        label_encoder = None
        y = y_raw.values.astype(float)
        strat_outer = None

    idx_all = np.arange(len(X_raw_df))
    idx_tr_full, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=strat_outer, shuffle=True, random_state=random_state
    )

    X_train_full_df = X_raw_df.iloc[idx_tr_full].reset_index(drop=True)
    X_test_df = X_raw_df.iloc[idx_test].reset_index(drop=True)
    y_train_full = y[idx_tr_full]
    y_test = y[idx_test]

    if task == "Klasifikasi" and pd.Series(y_train_full).value_counts().min() >= 2:
        strat_int = y_train_full
    else:
        strat_int = None

    idx_tr_sub = np.arange(len(X_train_full_df))
    idx_int_tr, idx_val = train_test_split(
        idx_tr_sub, test_size=0.20, stratify=strat_int, shuffle=True, random_state=random_state
    )

    X_int_train_df = X_train_full_df.iloc[idx_int_tr].reset_index(drop=True)
    X_val_df = X_train_full_df.iloc[idx_val].reset_index(drop=True)
    y_int_train = y_train_full[idx_int_tr]
    y_val = y_train_full[idx_val]

    X_int_tr_s, X_val_s, _, _, _ = _fit_transform_features(
        X_int_train_df, X_val_df, cat_cols, num_cols
    )
    X_tr_full_s, X_test_s, cat_enc_full, imp_full, scl_full = _fit_transform_features(
        X_train_full_df, X_test_df, cat_cols, num_cols
    )

    cat_categories: dict[str, list[str]] = {}
    if cat_enc_full is not None:
        for col_name, cats in zip(cat_cols, cat_enc_full.categories_):
            cat_categories[col_name] = [str(v) for v in cats]

    return {
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_categories": cat_categories,
        "label_encoder": label_encoder,
        "X_raw_df": X_train_full_df,
        "y_raw_series": y_raw,
        "cat_enc_full": cat_enc_full,
        "imp_full": imp_full,
        "scl_full": scl_full,
        "X_int_tr": X_int_tr_s,
        "y_int_tr": y_int_train,
        "X_val": X_val_s,
        "y_val": y_val,
        "X_tr_full": X_tr_full_s,
        "y_tr_full": y_train_full,
        "X_test": X_test_s,
        "y_test": y_test,
    }


def transform_new_dataframe(
    df_new: pd.DataFrame, prep: dict[str, Any]
) -> np.ndarray:
    """Transform unseen inference rows using the exact fitted training pipeline."""
    feat_names: list[str] = prep["feature_names"]
    work = pd.DataFrame(index=df_new.index)
    for col in feat_names:
        if col in df_new.columns:
            work[col] = df_new[col]
        else:
            work[col] = np.nan

    cat_cols: list[str] = prep["cat_cols"]
    num_cols: list[str] = prep["num_cols"]
    if cat_cols and prep["cat_enc_full"] is not None:
        work[cat_cols] = prep["cat_enc_full"].transform(work[cat_cols].astype(str))
    for col in num_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    vals = work.replace([np.inf, -np.inf], np.nan).values.astype(float)
    return prep["scl_full"].transform(prep["imp_full"].transform(vals))


def build_custom_model(
    model_name: str,
    task: str,
    params: dict[str, Any] | None = None,
    fast_mode: bool = False,
) -> Any:
    """Instantiate classifier or regressor matching the active task and hyperparameters."""
    params = params or {}
    if task == "Klasifikasi":
        if model_name == "XGBoost Classifier":
            return XGBClassifier(
                n_estimators=45 if fast_mode else params.get("n_estimators", 120),
                max_depth=params.get("max_depth", 4),
                learning_rate=params.get("learning_rate", 0.08),
                subsample=params.get("subsample", 0.9),
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )
        if model_name == "SVC (Kernel RBF)":
            return SVC(
                kernel=params.get("kernel", "rbf"),
                C=params.get("C", 1.5),
                gamma=params.get("gamma", "scale"),
                probability=True,
                random_state=42,
            )
        if model_name == "Random Forest Classifier":
            return RandomForestClassifier(
                n_estimators=45 if fast_mode else params.get("n_estimators", 120),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2),
                random_state=42,
                n_jobs=1,
            )
        return LogisticRegression(C=params.get("C", 1.0), max_iter=1000, random_state=42)

    if model_name == "XGBoost Regressor":
        return XGBRegressor(
            n_estimators=45 if fast_mode else params.get("n_estimators", 120),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("learning_rate", 0.08),
            subsample=params.get("subsample", 0.9),
            random_state=42,
            n_jobs=1,
        )
    if model_name == "SVR (Kernel RBF)":
        return SVR(
            kernel=params.get("kernel", "rbf"),
            C=params.get("C", 10.0),
            epsilon=params.get("epsilon", 0.1),
            gamma=params.get("gamma", "scale"),
        )
    if model_name == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=45 if fast_mode else params.get("n_estimators", 120),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            random_state=42,
            n_jobs=1,
        )
    return Ridge(alpha=params.get("alpha", 1.0))


class FitnessEvaluator:
    """Memoized fitness evaluator supporting holdout or K-fold CV with parsimony penalty."""

    def __init__(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        task: str,
        model_name: str,
        metric_name: str,
        cv_folds: int = 1,
        parsimony_lambda: float = 0.01,
        X_tr_full: np.ndarray | None = None,
        y_tr_full: np.ndarray | None = None,
    ) -> None:
        self.X_tr = X_tr
        self.y_tr = y_tr
        self.X_va = X_va
        self.y_va = y_va
        self.task = task
        self.model_name = model_name
        self.metric_name = metric_name
        self.cv_folds = cv_folds
        self.parsimony_lambda = parsimony_lambda
        self.X_cv = X_tr_full if (cv_folds > 1 and X_tr_full is not None) else X_tr
        self.y_cv = y_tr_full if (cv_folds > 1 and y_tr_full is not None) else y_tr
        self.total_features = X_tr.shape[1]
        self._cache: dict[bytes, tuple[float, float]] = {}
        self.cache_hits = 0
        self.total_calls = 0

        if cv_folds > 1:
            if task == "Klasifikasi" and pd.Series(self.y_cv).value_counts().min() >= cv_folds:
                self._splits = list(
                    StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42).split(
                        self.X_cv, self.y_cv
                    )
                )
            else:
                self._splits = list(
                    KFold(n_splits=cv_folds, shuffle=True, random_state=42).split(
                        self.X_cv, self.y_cv
                    )
                )
        else:
            self._splits = []

        # Compute baseline reference RMSE once so parsimony penalty stays scale-invariant
        self.baseline_rmse = 1.0
        if task == "Regresi" and metric_name == "Neg-RMSE":
            all_mask = np.ones(self.total_features, dtype=int)
            raw_base, _ = self._compute_raw_and_score(all_mask, skip_norm=True)
            self.baseline_rmse = max(abs(raw_base), 1e-6)
            self._cache.clear()
            self.total_calls = 0

    def _score_predictions(self, y_true: np.ndarray, preds: np.ndarray) -> float:
        if self.task == "Klasifikasi":
            if self.metric_name == "F1-Macro":
                return float(f1_score(y_true, preds, average="macro"))
            return float(accuracy_score(y_true, preds))
        if self.metric_name == "R2-Score":
            return float(r2_score(y_true, preds))
        return float(-root_mean_squared_error(y_true, preds))

    def _compute_raw_and_score(
        self, mask: np.ndarray, skip_norm: bool = False
    ) -> tuple[float, float]:
        idx = np.where(mask == 1)[0]
        if len(idx) == 0:
            return -np.inf, -np.inf

        if self.cv_folds <= 1:
            clf = build_custom_model(self.model_name, self.task, fast_mode=True)
            clf.fit(self.X_tr[:, idx], self.y_tr)
            preds = clf.predict(self.X_va[:, idx])
            raw = self._score_predictions(self.y_va, preds)
        else:
            fold_scores = []
            for tr_i, va_i in self._splits:
                clf = build_custom_model(self.model_name, self.task, fast_mode=True)
                clf.fit(self.X_cv[tr_i][:, idx], self.y_cv[tr_i])
                preds = clf.predict(self.X_cv[va_i][:, idx])
                fold_scores.append(self._score_predictions(self.y_cv[va_i], preds))
            raw = float(np.mean(fold_scores))

        k = len(idx)
        frac = k / max(self.total_features, 1)
        if skip_norm:
            return raw, raw
        if self.task == "Regresi" and self.metric_name == "Neg-RMSE":
            # Normalized negative RMSE minus parsimony penalty
            norm_neg_rmse = raw / self.baseline_rmse
            opt_score = norm_neg_rmse - self.parsimony_lambda * frac
        else:
            opt_score = raw - self.parsimony_lambda * frac
        return raw, float(opt_score)

    def evaluate(self, mask: np.ndarray) -> tuple[float, float]:
        """Return (raw_validation_metric, parsimony_adjusted_opt_score) with memoization."""
        self.total_calls += 1
        # Kunci cache berbasis representasi byte vektor biner agar mask identik tidak dihitung ulang
        key = mask.astype(np.uint8).tobytes()
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        res = self._compute_raw_and_score(mask)
        self._cache[key] = res
        return res


def is_better_sol(f_new: float, k_new: int, f_best: float, k_best: int) -> bool:
    """Parsimony-first tie-breaking when fitness values differ within epsilon=1e-7."""
    return (f_new > f_best + 1e-7) or (abs(f_new - f_best) <= 1e-7 and k_new < k_best)


def remove_duplicates(pop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ensure every chromosome in the population is unique and non-empty."""
    unique_list: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    n_bits = pop.shape[1]
    for ind in pop:
        key = tuple(ind.tolist())
        if key not in seen and np.sum(ind) > 0:
            seen.add(key)
            unique_list.append(ind.copy())
    attempts = 0
    while len(unique_list) < len(pop) and attempts < 60:
        cand = rng.integers(0, 2, size=n_bits)
        if np.sum(cand) == 0:
            cand[rng.integers(0, n_bits)] = 1
        key = tuple(cand.tolist())
        if key not in seen:
            seen.add(key)
            unique_list.append(cand)
        attempts += 1
    while len(unique_list) < len(pop):
        cand = rng.integers(0, 2, size=n_bits)
        if np.sum(cand) == 0:
            cand[rng.integers(0, n_bits)] = 1
        unique_list.append(cand)
    return np.array(unique_list, dtype=int)


def run_ga_only(
    evaluator: FitnessEvaluator,
    N: int = 6,
    generations: int = 4,
    Cr: float = 0.7,
    Mr: float = 0.2,
    S: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Standard Genetic Algorithm with tournament selection and elitism."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_feats = evaluator.total_features

    pop = remove_duplicates(rng.integers(0, 2, size=(N, n_feats)), rng)
    evals = [evaluator.evaluate(ind) for ind in pop]
    raw_fits = np.array([e[0] for e in evals])
    opt_fits = np.array([e[1] for e in evals])

    best_idx = int(np.argmax(opt_fits))
    x_best = pop[best_idx].copy()
    opt_best = float(opt_fits[best_idx])
    raw_best = float(raw_fits[best_idx])

    curve = [
        {
            "Evaluasi": 1,
            "Best_Fitness": raw_best,
            "Jumlah_Fitur": int(np.sum(x_best)),
            "Metode": "GA Murni",
        }
    ]
    eval_step = 1

    for _ in range(generations):
        offspring: list[np.ndarray] = [x_best.copy()]  # Elitism preserves best mask
        while len(offspring) < N:
            i1 = rng.choice(N, size=min(S, N), replace=False)
            p1 = pop[i1[np.argmax(opt_fits[i1])]].copy()
            i2 = rng.choice(N, size=min(S, N), replace=False)
            p2 = pop[i2[np.argmax(opt_fits[i2])]].copy()

            if rng.random() < Cr and n_feats > 1:
                pt = int(rng.integers(1, n_feats))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1.copy(), p2.copy()

            for c in (c1, c2):
                m_mask = rng.random(n_feats) < Mr
                c[m_mask] = 1 - c[m_mask]
                if np.sum(c) == 0:
                    c[rng.integers(0, n_feats)] = 1

            offspring.append(c1)
            if len(offspring) < N:
                offspring.append(c2)

        pop = remove_duplicates(np.array(offspring[:N]), rng)
        evals = [evaluator.evaluate(ind) for ind in pop]
        raw_fits = np.array([e[0] for e in evals])
        opt_fits = np.array([e[1] for e in evals])

        for ind, r_fit, o_fit in zip(pop, raw_fits, opt_fits):
            eval_step += 1
            if is_better_sol(float(o_fit), int(np.sum(ind)), opt_best, int(np.sum(x_best))):
                opt_best = float(o_fit)
                raw_best = float(r_fit)
                x_best = ind.copy()
            curve.append(
                {
                    "Evaluasi": eval_step,
                    "Best_Fitness": raw_best,
                    "Jumlah_Fitur": int(np.sum(x_best)),
                    "Metode": "GA Murni",
                }
            )

    return np.where(x_best == 1)[0], (time.perf_counter() - t0) * 1000, pd.DataFrame(curve)


def run_sa_only(
    evaluator: FitnessEvaluator,
    max_iter: int = 24,
    T_init: float = 95.0,
    alpha: float = 0.9,
    seed: int = 42,
) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Standard Simulated Annealing with single-bit neighborhood search."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_feats = evaluator.total_features

    curr = rng.integers(0, 2, size=n_feats)
    if np.sum(curr) == 0:
        curr[rng.integers(0, n_feats)] = 1
    r_curr, o_curr = evaluator.evaluate(curr)

    x_best = curr.copy()
    raw_best = float(r_curr)
    opt_best = float(o_curr)
    T = T_init

    curve = [
        {
            "Evaluasi": 1,
            "Best_Fitness": raw_best,
            "Jumlah_Fitur": int(np.sum(x_best)),
            "Metode": "SA Murni",
        }
    ]
    scale_factor = 100.0

    for step in range(2, max_iter + 1):
        neighbor = curr.copy()
        flip_i = int(rng.integers(0, n_feats))
        neighbor[flip_i] = 1 - neighbor[flip_i]
        if np.sum(neighbor) == 0:
            neighbor[rng.integers(0, n_feats)] = 1

        r_neigh, o_neigh = evaluator.evaluate(neighbor)
        if o_neigh >= o_curr:
            curr, r_curr, o_curr = neighbor, r_neigh, o_neigh
        else:
            delta = (o_neigh - o_curr) * scale_factor
            if rng.random() < min(1.0, np.exp(np.clip(delta / max(T, 1e-5), -50, 0))):
                curr, r_curr, o_curr = neighbor, r_neigh, o_neigh

        if is_better_sol(float(o_curr), int(np.sum(curr)), opt_best, int(np.sum(x_best))):
            opt_best = float(o_curr)
            raw_best = float(r_curr)
            x_best = curr.copy()

        curve.append(
            {
                "Evaluasi": step,
                "Best_Fitness": raw_best,
                "Jumlah_Fitur": int(np.sum(x_best)),
                "Metode": "SA Murni",
            }
        )
        T *= alpha

    return np.where(x_best == 1)[0], (time.perf_counter() - t0) * 1000, pd.DataFrame(curve)


def run_ahga_sa(
    evaluator: FitnessEvaluator,
    use_preselect: bool = True,
    n_pre_estimators: int = 15,
    N: int = 6,
    n_gen_stage1: int = 2,
    n_gen_stage2: int = 2,
    Cr: float = 0.7,
    Mr: float = 0.2,
    S: int = 2,
    T_init: float = 95.0,
    alpha: float = 0.9,
    seed: int = 42,
) -> tuple[np.ndarray, float, pd.DataFrame, int]:
    """Adaptive Hybrid Genetic Algorithm - Simulated Annealing (4-stage architecture)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    total_feats = evaluator.total_features

    # Stage A: Hybrid Feature Pre-Screening (XGBoost Gain + Mutual Info + Correlation)
    pre_model = (
        XGBClassifier(
            n_estimators=n_pre_estimators, eval_metric="logloss", random_state=42, n_jobs=1
        )
        if evaluator.task == "Klasifikasi"
        else XGBRegressor(n_estimators=n_pre_estimators, random_state=42, n_jobs=1)
    )
    pre_model.fit(evaluator.X_tr, evaluator.y_tr)
    xgb_imps = pre_model.feature_importances_

    if evaluator.task == "Klasifikasi":
        mi_imps = mutual_info_classif(evaluator.X_tr, evaluator.y_tr, random_state=42)
    else:
        mi_imps = mutual_info_regression(evaluator.X_tr, evaluator.y_tr, random_state=42)

    corr_imps = np.array([
        abs(float(np.corrcoef(evaluator.X_tr[:, j], evaluator.y_tr)[0, 1]))
        if np.std(evaluator.X_tr[:, j]) > 0
        else 0.0
        for j in range(total_feats)
    ])
    corr_imps = np.nan_to_num(corr_imps, nan=0.0)

    # Pembentukan skor gabungan (XGBoost 45% + Mutual Info 35% + Korelasi |r| 20%)
    xgb_norm = xgb_imps / max(float(xgb_imps.max()), 1e-9)
    mi_norm = mi_imps / max(float(mi_imps.max()), 1e-9)
    corr_norm = corr_imps / max(float(corr_imps.max()), 1e-9)
    combined_score = 0.45 * xgb_norm + 0.35 * mi_norm + 0.20 * corr_norm

    if use_preselect and total_feats > 10:
        keep_count = min(total_feats, max(6, int(np.ceil(total_feats * 0.60))))
        positive_idx = np.where((xgb_imps > 0) | (mi_norm > 0.15) | (corr_norm > 0.25))[0]
        if len(positive_idx) < keep_count:
            pre_idx = np.sort(np.argsort(combined_score)[::-1][:keep_count])
        else:
            max_keep = min(len(positive_idx), max(keep_count, int(np.ceil(total_feats * 0.80))))
            pre_idx = np.sort(np.argsort(combined_score)[::-1][:max_keep])
    else:
        pre_idx = np.arange(total_feats)

    k_feats = len(pre_idx)
    sub_scores = combined_score[pre_idx]
    sub_rank = np.argsort(sub_scores)[::-1]

    def eval_sub(sub_mask: np.ndarray) -> tuple[float, float]:
        full_mask = np.zeros(total_feats, dtype=int)
        full_mask[pre_idx[sub_mask == 1]] = 1
        return evaluator.evaluate(full_mask)

    def enforce_count(mask: np.ndarray, allowed_counts: set[int]) -> np.ndarray:
        tk = max(1, min(k_feats, int(rng.choice(list(allowed_counts)))))
        ones = np.where(mask == 1)[0]
        zeros = np.where(mask == 0)[0]
        out = mask.copy()
        if len(ones) > tk:
            out[rng.choice(ones, size=len(ones) - tk, replace=False)] = 0
        elif len(ones) < tk and len(zeros) > 0:
            add_n = min(len(zeros), tk - len(ones))
            out[rng.choice(zeros, size=add_n, replace=False)] = 1
        return out

    # Informed warm-start seeding alongside random exploration chromosomes
    seed_pop: list[np.ndarray] = []
    for frac in (0.35, 0.55, 0.75):
        if len(seed_pop) < N - 1 and k_feats >= 3:
            vec = np.zeros(k_feats, dtype=int)
            top_m = max(1, min(k_feats, int(np.ceil(k_feats * frac))))
            vec[sub_rank[:top_m]] = 1
            seed_pop.append(vec)
    while len(seed_pop) < N:
        rand_vec = rng.integers(0, 2, size=k_feats)
        if np.sum(rand_vec) == 0:
            rand_vec[rng.integers(0, k_feats)] = 1
        seed_pop.append(rand_vec)

    P = remove_duplicates(np.array(seed_pop[:N], dtype=int), rng)
    evals = [eval_sub(ind) for ind in P]
    raw_fits = np.array([e[0] for e in evals])
    opt_fits = np.array([e[1] for e in evals])

    x_best: np.ndarray | None = None
    opt_best = -np.inf
    raw_best = -np.inf
    curve: list[dict[str, Any]] = []
    eval_step = 0
    T = T_init
    scale_factor = 100.0

    for ind, r_fit, o_fit in zip(P, raw_fits, opt_fits):
        eval_step += 1
        cnt = int(np.sum(ind))
        best_cnt = int(np.sum(x_best)) if x_best is not None else 10**9
        if is_better_sol(float(o_fit), cnt, opt_best, best_cnt):
            opt_best, raw_best, x_best = float(o_fit), float(r_fit), ind.copy()
        curve.append(
            {
                "Evaluasi": eval_step,
                "Best_Fitness": raw_best,
                "Jumlah_Fitur": int(np.sum(x_best)),
                "Metode": "AHGA-SA (Proposed)",
            }
        )

    assert x_best is not None
    elite_counts: list[int] = [int(np.sum(x_best))]

    for stage in (1, 2):
        n_gens = n_gen_stage1 if stage == 1 else n_gen_stage2
        if stage == 2:
            # Stage D: Adaptive Cardinality Compression (C*) around top Stage-1 elites
            top_indices = np.argsort(opt_fits)[::-1][: max(2, N // 2)]
            c_star_set = {int(np.sum(P[idx])) for idx in top_indices} | {int(np.sum(x_best))}
            best_k = int(np.sum(x_best))
            c_star_set.add(max(1, best_k - 1))
            if best_k + 1 <= k_feats:
                c_star_set.add(best_k + 1)

            P_new: list[np.ndarray] = [x_best.copy()]  # Elitism preserves Stage-1 champion
            while len(P_new) < N:
                tk = max(1, min(k_feats, int(rng.choice(list(c_star_set)))))
                vec = np.zeros(k_feats, dtype=int)
                vec[rng.choice(k_feats, size=tk, replace=False)] = 1
                P_new.append(vec)
            P = remove_duplicates(np.array(P_new[:N]), rng)
            evals = [eval_sub(ind) for ind in P]
            raw_fits = np.array([e[0] for e in evals])
            opt_fits = np.array([e[1] for e in evals])
            for ind, r_fit, o_fit in zip(P, raw_fits, opt_fits):
                eval_step += 1
                if is_better_sol(float(o_fit), int(np.sum(ind)), opt_best, int(np.sum(x_best))):
                    opt_best, raw_best, x_best = float(o_fit), float(r_fit), ind.copy()
                curve.append(
                    {
                        "Evaluasi": eval_step,
                        "Best_Fitness": raw_best,
                        "Jumlah_Fitur": int(np.sum(x_best)),
                        "Metode": "AHGA-SA (Proposed)",
                    }
                )
        else:
            c_star_set = set(elite_counts)

        for _ in range(n_gens):
            # Stage B: GA Population Exploration + Adaptive Tournament Selection
            offspring: list[np.ndarray] = [x_best.copy()]
            ratio = T / max(T_init, 1e-5)
            eff_S = max(2, min(N, int(round(S + (1.0 - ratio) * (N - S)))))

            while len(offspring) < N:
                i1 = rng.choice(N, size=eff_S, replace=False)
                p1 = P[i1[np.argmax(opt_fits[i1])]].copy()
                i2 = rng.choice(N, size=eff_S, replace=False)
                p2 = P[i2[np.argmax(opt_fits[i2])]].copy()

                if rng.random() < Cr and k_feats > 1:
                    pt = int(rng.integers(1, k_feats))
                    c1 = np.concatenate([p1[:pt], p2[pt:]])
                    c2 = np.concatenate([p2[:pt], p1[pt:]])
                else:
                    c1, c2 = p1.copy(), p2.copy()

                for c in (c1, c2):
                    m_mask = rng.random(k_feats) < Mr
                    c[m_mask] = 1 - c[m_mask]
                    if np.sum(c) == 0:
                        c[rng.integers(0, k_feats)] = 1
                    if stage == 2:
                        c[:] = enforce_count(c, c_star_set)

                offspring.append(c1)
                if len(offspring) < N:
                    offspring.append(c2)

            off_arr = np.array(offspring[:N], dtype=int)

            # Stage C: Memetic Simulated Annealing Local Search on offspring (skip slot 0 elite)
            for i in range(N):
                r_child, o_child = eval_sub(off_arr[i])
                neighbor = off_arr[i].copy()
                flip_idx = int(rng.integers(0, k_feats))
                neighbor[flip_idx] = 1 - neighbor[flip_idx]
                if np.sum(neighbor) == 0:
                    neighbor[rng.integers(0, k_feats)] = 1
                if stage == 2:
                    neighbor = enforce_count(neighbor, c_star_set)

                r_neigh, o_neigh = eval_sub(neighbor)
                if o_neigh >= o_child:
                    off_arr[i], r_child, o_child = neighbor, r_neigh, o_neigh
                elif i > 0:
                    delta = (o_neigh - o_child) * scale_factor
                    if rng.random() < min(1.0, np.exp(np.clip(delta / max(T, 1e-5), -50, 0))):
                        off_arr[i], r_child, o_child = neighbor, r_neigh, o_neigh

                eval_step += 1
                cnt = int(np.sum(off_arr[i]))
                if is_better_sol(float(o_child), cnt, opt_best, int(np.sum(x_best))):
                    opt_best, raw_best, x_best = float(o_child), float(r_child), off_arr[i].copy()
                curve.append(
                    {
                        "Evaluasi": eval_step,
                        "Best_Fitness": raw_best,
                        "Jumlah_Fitur": int(np.sum(x_best)),
                        "Metode": "AHGA-SA (Proposed)",
                    }
                )

            P = remove_duplicates(off_arr, rng)
            evals = [eval_sub(ind) for ind in P]
            raw_fits = np.array([e[0] for e in evals])
            opt_fits = np.array([e[1] for e in evals])
            T *= alpha

    return pre_idx[np.where(x_best == 1)[0]], (time.perf_counter() - t0) * 1000, pd.DataFrame(curve), k_feats


def evaluate_model_metrics(
    model: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    task: str,
    method_label: str,
    n_total_feats: int,
    n_sel_feats: int,
    fs_time_ms: float = 0.0,
) -> dict[str, Any]:
    """Train model on selected training columns and evaluate strictly on held-out test set."""
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_ms = (time.perf_counter() - t0) * 1000
    y_pred = model.predict(X_te)

    if task == "Klasifikasi":
        acc = accuracy_score(y_te, y_pred) * 100
        f1 = f1_score(y_te, y_pred, average="macro") * 100
        prec = precision_score(y_te, y_pred, average="macro", zero_division=0) * 100
        rec = recall_score(y_te, y_pred, average="macro", zero_division=0) * 100
        mcc = matthews_corrcoef(y_te, y_pred)
        try:
            probs = model.predict_proba(X_te)
            auc = (
                roc_auc_score(y_te, probs[:, 1]) * 100
                if probs.shape[1] == 2
                else roc_auc_score(y_te, probs, multi_class="ovr") * 100
            )
        except Exception:
            auc = np.nan

        return {
            "Metode": method_label,
            "Jumlah Fitur": int(n_sel_feats),
            "Reduksi (%)": round((1 - n_sel_feats / max(n_total_feats, 1)) * 100, 1),
            "Accuracy (%)": round(acc, 2),
            "F1-Macro (%)": round(f1, 2),
            "Precision (%)": round(prec, 2),
            "Recall (%)": round(rec, 2),
            "MCC": round(mcc, 4),
            "AUC-ROC (%)": round(auc, 2) if not np.isnan(auc) else np.nan,
            "FS Time (ms)": round(fs_time_ms, 1),
            "Train Time (ms)": round(train_ms, 1),
            "_model": model,
            "_y_pred": y_pred,
        }

    rmse = root_mean_squared_error(y_te, y_pred)
    mae = mean_absolute_error(y_te, y_pred)
    r2 = r2_score(y_te, y_pred)
    n = len(y_te)
    rss = float(np.sum((y_te - y_pred) ** 2))
    aic = n * np.log(max(rss / max(n, 1), 1e-12)) + 2 * n_sel_feats
    bic = n * np.log(max(rss / max(n, 1), 1e-12)) + n_sel_feats * np.log(max(n, 1))

    return {
        "Metode": method_label,
        "Jumlah Fitur": int(n_sel_feats),
        "Reduksi (%)": round((1 - n_sel_feats / max(n_total_feats, 1)) * 100, 1),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2-Score": round(r2, 4),
        "AIC": round(aic, 2),
        "BIC": round(bic, 2),
        "FS Time (ms)": round(fs_time_ms, 1),
        "Train Time (ms)": round(train_ms, 1),
        "_model": model,
        "_y_pred": y_pred,
    }


def benchmark_all_models(
    prep: dict[str, Any],
    chosen_idx: np.ndarray,
    subset_label: str,
    task: str,
) -> pd.DataFrame:
    """Benchmark all four candidate algorithms on the same feature subset."""
    n_total = len(prep["feature_names"])
    X_tr = prep["X_tr_full"][:, chosen_idx]
    X_te = prep["X_test"][:, chosen_idx]
    rows: list[dict[str, Any]] = []
    for m_name in get_candidate_models(task):
        mod = build_custom_model(m_name, task, fast_mode=False)
        res = evaluate_model_metrics(
            mod,
            X_tr,
            prep["y_tr_full"],
            X_te,
            prep["y_test"],
            task,
            m_name,
            n_total,
            len(chosen_idx),
            0.0,
        )
        res_clean = {k: v for k, v in res.items() if not k.startswith("_") and k != "FS Time (ms)"}
        res_clean["Subset"] = subset_label
        rows.append(res_clean)

    df_bench = pd.DataFrame(rows)
    if task == "Klasifikasi":
        df_bench = df_bench.sort_values(
            ["F1-Macro (%)", "Accuracy (%)"], ascending=[False, False]
        )
    else:
        df_bench = df_bench.sort_values(["RMSE", "R2-Score"], ascending=[True, False])
    return df_bench.reset_index(drop=True)


def compute_feature_attribution(
    model: Any,
    model_name: str,
    task: str,
    X_tr_sel: np.ndarray,
    X_te_sel: np.ndarray,
    y_te_sel: np.ndarray,
    selected_names: list[str],
) -> dict[str, Any]:
    """Compute SHAP values (interactive-ready) with Permutation Importance fallback."""
    if SHAP_AVAILABLE:
        try:
            X_eval = X_te_sel[: min(80, len(X_te_sel))]
            if "XGBoost" in model_name or "Random Forest" in model_name:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_eval)
            elif "Logistic" in model_name or "Ridge" in model_name:
                explainer = shap.LinearExplainer(model, X_tr_sel[: min(100, len(X_tr_sel))])
                shap_vals = explainer.shap_values(X_eval)
            else:
                bg = shap.sample(X_tr_sel, min(12, len(X_tr_sel)), random_state=42)
                fn_pred = model.predict_proba if task == "Klasifikasi" else model.predict
                explainer = shap.KernelExplainer(fn_pred, bg)
                X_eval = X_te_sel[: min(25, len(X_te_sel))]
                shap_vals = explainer.shap_values(X_eval, nsamples=64, silent=True)

            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
            elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 1]

            mean_abs = np.abs(shap_vals).mean(axis=0)
            dom_df = pd.DataFrame(
                {
                    "Fitur": selected_names,
                    "Skor Kontribusi": mean_abs,
                    "Kontribusi (%)": (mean_abs / max(float(mean_abs.sum()), 1e-9)) * 100,
                }
            ).sort_values("Skor Kontribusi", ascending=True)

            # Build long-form signed impact dataframe for interactive Plotly dot/strip chart
            impact_rows = []
            for j, fname in enumerate(selected_names):
                col_vals = X_eval[:, j]
                c_min, c_max = float(col_vals.min()), float(col_vals.max())
                norm_vals = (col_vals - c_min) / max(c_max - c_min, 1e-9)
                for row_i in range(len(X_eval)):
                    impact_rows.append(
                        {
                            "Fitur": fname,
                            "SHAP Value": float(shap_vals[row_i, j]),
                            "Nilai Fitur (Ternormalisasi)": float(norm_vals[row_i]),
                            "Nilai Z-Score": float(col_vals[row_i]),
                        }
                    )
            return {
                "method": "SHAP",
                "summary_df": dom_df,
                "impact_df": pd.DataFrame(impact_rows),
            }
        except Exception:
            pass

    perm = permutation_importance(
        model, X_te_sel, y_te_sel, n_repeats=10, random_state=42, n_jobs=1
    )
    imp_vals = np.maximum(perm.importances_mean, 0)
    if imp_vals.sum() == 0:
        imp_vals = np.abs(perm.importances_mean) + 1e-6

    dom_df = pd.DataFrame(
        {
            "Fitur": selected_names,
            "Skor Kontribusi": imp_vals,
            "Kontribusi (%)": (imp_vals / max(float(imp_vals.sum()), 1e-9)) * 100,
        }
    ).sort_values("Skor Kontribusi", ascending=True)
    return {"method": "Permutation Importance", "summary_df": dom_df, "impact_df": None}


def export_pipeline_bytes(
    prep: dict[str, Any],
    chosen_idx: np.ndarray,
    model: Any,
    model_name: str,
    subset_name: str,
    task: str,
    target_col: str,
    metrics: dict[str, Any],
) -> bytes:
    """Serialize complete preprocessing + feature mask + tuned model bundle with joblib."""
    bundle = {
        "task": task,
        "target_col": target_col,
        "model_name": model_name,
        "subset_name": subset_name,
        "feature_names": prep["feature_names"],
        "selected_indices": chosen_idx.tolist(),
        "selected_features": [prep["feature_names"][i] for i in chosen_idx],
        "cat_cols": prep["cat_cols"],
        "num_cols": prep["num_cols"],
        "cat_enc_full": prep["cat_enc_full"],
        "imp_full": prep["imp_full"],
        "scl_full": prep["scl_full"],
        "label_encoder": prep["label_encoder"],
        "model": model,
        "test_metrics": {k: v for k, v in metrics.items() if not k.startswith("_")},
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()
