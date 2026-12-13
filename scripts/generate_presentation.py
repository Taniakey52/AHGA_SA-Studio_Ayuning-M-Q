"""Generate a polished 12-slide PowerPoint presentation (.pptx) for AHGA-SA Studio."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_DIR / "hasil_pembuktian_ahgasa"
OUT_PPTX = PROJECT_DIR / "Presentasi_AHGA_SA_Studio.pptx"

NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SKY = RGBColor(0x02, 0x84, 0xC7)
GREEN = RGBColor(0x05, 0x96, 0x69)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x47, 0x55, 0x69)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
SOFT_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_GREEN = RGBColor(0xEC, 0xFD, 0xF5)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.25), Inches(11.4), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = "Calibri"
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.name = "Calibri"
    r2.font.size = Pt(12.5)
    r2.font.color.rgb = SLATE

    # Slide number pill
    pg = slide.shapes.add_textbox(Inches(12.2), Inches(0.3), Inches(0.65), Inches(0.4))
    ptf = pg.text_frame
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = f"{page_num}/12"
    pr.font.name = "Calibri"
    pr.font.size = Pt(11)
    pr.font.bold = True
    pr.font.color.rgb = SLATE


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent: RGBColor = BLUE,
    bg: RGBColor = WHITE,
    title_size: int = 14,
    body_size: int = 12,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16)
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = "Calibri"
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    for b in bullets:
        p = tf.add_paragraph()
        p.space_before = Pt(5)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.name = "Calibri"
        r.font.size = Pt(body_size)
        r.font.color.rgb = SLATE


def add_kpi_tile(
    slide, left: float, top: float, width: float, height: float, label: str, val: str, sub: str, color: RGBColor
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.05
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = color
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label.upper()
    r1.font.name = "Calibri"
    r1.font.size = Pt(10)
    r1.font.bold = True
    r1.font.color.rgb = SLATE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    r2 = p2.add_run()
    r2.text = val
    r2.font.name = "Calibri"
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = color

    p3 = tf.add_paragraph()
    p3.space_before = Pt(2)
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = "Calibri"
    r3.font.size = Pt(11)
    r3.font.color.rgb = SLATE


def add_table(
    slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: int = 11
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, row in enumerate(rows, start=1):
        bg = WHITE if i % 2 == 1 else RGBColor(0xF1, 0xF5, 0xF9)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = NAVY
            if "AHGA-SA" in val or "SVC" in val or "0,8762" in val or "63,7%" in val:
                r.font.bold = True


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_presentation() -> None:
    with (ASSETS_DIR / "verified_summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: COVER
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(0.14), Inches(4.3))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = BLUE
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.5), Inches(11.0), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p_tag = tf.paragraphs[0]
    rt = p_tag.add_run()
    rt.text = "LAPORAN TEKNIS & PENGEMBANGAN SISTEM · KOMPUTASI STATISTIKA INTENSIF (2026)"
    rt.font.name = "Calibri"
    rt.font.size = Pt(13)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    p_title = tf.add_paragraph()
    p_title.space_before = Pt(14)
    r_title = p_title.add_run()
    r_title.text = "AHGA-SA Studio"
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(46)
    r_title.font.bold = True
    r_title.font.color.rgb = WHITE

    p_sub = tf.add_paragraph()
    p_sub.space_before = Pt(8)
    r_sub = p_sub.add_run()
    r_sub.text = (
        "Sistem Optimasi Dua Lapis Berbasis Seleksi Fitur Metaheuristik Hibrida "
        "dan Pemodelan Prediktif Non-Linear Lintas Domain"
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(21)
    r_sub.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    p_auth = tf.add_paragraph()
    p_auth.space_before = Pt(36)
    r_auth = p_auth.add_run()
    r_auth.text = "Ayuning Maretania Q.  |  Departemen Statistika, Institut Teknologi Sepuluh Nopember (ITS)"
    r_auth.font.name = "Calibri"
    r_auth.font.size = Pt(15)
    r_auth.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    set_notes(
        s1,
        "Slide pembuka memperkenalkan AHGA-SA Studio: sistem optimasi dua lapis yang menggabungkan "
        "seleksi fitur metaheuristik hibrida (GA + SA) dan penyetelan hyperparameter berbasis validasi bebas kebocoran data."
    )

    # ------------------------------------------------------------------
    # SLIDE 2: LATAR BELAKANG & MOTIVASI
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, BG_LIGHT)
    add_header(s2, "Latar Belakang & Masalah Nyata", "Mengapa seleksi fitur dan optimasi dua lapis diperlukan di berbagai domain", 2)

    add_card(
        s2, 0.55, 1.35, 5.95, 2.65,
        "1. Kutukan Dimensionalitas & Multikolinearitas",
        [
            "Sensor IoMT, skor kredit, reaktor kimia, dan energi bangunan menghasilkan banyak fitur redundan (|r| > 0,80) dan derau.",
            "Rasio p/n tinggi memperbesar varians estimasi, memicu overfitting, dan memperlambat latih/inferensi.",
            "Metode filter cepat tetapi mengabaikan interaksi non-linear antar-variabel pada model hilir."
        ],
        accent=BLUE,
    )
    add_card(
        s2, 6.80, 1.35, 5.95, 2.65,
        "2. Kelemahan Prototipe Awal & Peluang Perbaikan",
        [
            "GA murni kuat eksplorasi global tetapi lemah eksploitasi lokal; SA murni kuat eksploitasi lokal tetapi lambat di dimensi tinggi.",
            "Implementasi awal memakai 1 split validasi 16% dan inisialisasi acak, sehingga pada regresi non-linear RMSE sempat naik (2,42 → 3,83).",
            "Diperlukan AHGA-SA dengan 3-Fold CV termemoisasi, warm-start seeding, elitisme, dan penalti parsimoni skala-invarian."
        ],
        accent=AMBER,
    )
    add_card(
        s2, 0.55, 4.25, 12.20, 2.65,
        "3. Solusi AHGA-SA Studio (Zero-Leakage + Optimasi Dua Lapis)",
        [
            "Mengadaptasi kerangka Alzughaibi dkk. (2026) dari klasifikasi biner IDS menjadi platform lintas tugas (Klasifikasi & Regresi Non-Linear).",
            "Lapis 1 (Ruang Fitur): Pangkas dimensi secara agresif (50%–61%) tanpa mengorbankan sinyal kausal.",
            "Lapis 2 (Ruang Model & Parameter): Auto-benchmark 4 kandidat algoritma + GridSearchCV 5-Fold + bukti ablasi langsung.",
            "Siap pakai: Interpretabilitas SHAP interaktif, simulator what-if, prediksi batch CSV, dan ekspor pipeline (.joblib)."
        ],
        accent=GREEN, bg=SOFT_GREEN,
    )
    set_notes(s2, "Jelaskan motivasi penelitian: masalah dimensi tinggi, keterbatasan prototipe lama pada regresi non-linear, dan inovasi AHGA-SA Studio.")

    # ------------------------------------------------------------------
    # SLIDE 3: ARSITEKTUR 4-TAHAP AHGA-SA
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, BG_LIGHT)
    add_header(s3, "Inovasi Algoritma AHGA-SA (4 Tahap)", "Menggabungkan eksplorasi global GA, pemurnian lokal SA, dan kompresi kardinalitas", 3)

    stages = [
        ("Tahap A · Praseleksi Hibrida", BLUE, [
            "Skor gabungan: 0,45 XGBoost + 0,35 Mutual Info + 0,20 |r|.",
            "Menyaring derau awal dan menyuntikkan kandidat warm-start (top 35%, 55%, 75%) ke populasi awal."
        ]),
        ("Tahap B · Eksplorasi GA Adaptif", SKY, [
            "Elitisme menjaga x_best lintas generasi.",
            "Ukuran turnamen S_eff membesar adaptif seiring turunnya suhu T untuk beralih dari eksplorasi ke konvergensi."
        ]),
        ("Tahap C · Memetic SA Local Search", AMBER, [
            "Setiap keturunan GA diuji terhadap tetangga 1-bit-terbalik.",
            "Penerimaan Metropolis P = exp(κ·Δf / T) mencegah terjebak optimum lokal pada lanskap non-linear."
        ]),
        ("Tahap D · Kompresi Kardinalitas C*", GREEN, [
            "Tahap 2 mengunci ukuran subset ke himpunan elite C* (±1 di sekitar x_best).",
            "Penalti parsimoni λ=0,005 & aturan tie-breaking ε=10⁻⁷ memilih subset paling ringkas."
        ]),
    ]
    for idx, (st_title, st_col, st_buls) in enumerate(stages):
        add_card(s3, 0.55 + idx * 3.12, 1.35, 2.95, 3.35, st_title, st_buls, accent=st_col)

    add_card(
        s3, 0.55, 4.95, 12.20, 1.95,
        "Fungsi Objektif Termemoisasi (Skala-Invarian)",
        [
            "Regresi (Neg-RMSE): F_opt(x) = -RMSE(x) / RMSE_baseline - λ · (||x||_1 / p)  |  Klasifikasi: F_opt(x) = Metric(x) - λ · (||x||_1 / p).",
            "Cache bitmask (mask.tobytes()) menghemat ~25% evaluasi berulang (34–36 cache hit dari 138 panggilan pada tiap eksperimen)."
        ],
        accent=NAVY, bg=SOFT_BLUE,
    )
    set_notes(s3, "Bahasa bayi: Tahap A buang bumbu sampah & pilih bibit unggul; Tahap B jelajah kelompok; Tahap C poles tetangga SA; Tahap D kunci jumlah fitur paling ramping.")

    # ------------------------------------------------------------------
    # SLIDE 4: PROTOKOL ANTI-LEAKAGE & VALIDASI
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, BG_LIGHT)
    add_header(s4, "Protokol Praproses Bebas Kebocoran Data", "Isolasi ketat partisi uji, transformasi terfit di partisi latih, dan 3-Fold CV", 4)

    add_kpi_tile(s4, 0.55, 1.35, 3.85, 1.55, "Partisi Latih Penuh", "80%", "Digunakan untuk 3-Fold CV & GridSearchCV", BLUE)
    add_kpi_tile(s4, 4.70, 1.35, 3.85, 1.55, "Held-Out Test Set", "20%", "Terkunci total sejak awal hingga evaluasi akhir", RED)
    add_kpi_tile(s4, 8.85, 1.35, 3.90, 1.55, "Penghematan Evaluasi", "~25%", "34–36 cache hit per eksperimen lewat memoization", GREEN)

    add_card(
        s4, 0.55, 3.15, 6.00, 3.70,
        "Perbaikan Kebocoran pada Transformasi Fitur",
        [
            "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1) di-fit strictly di dalam partisi latih — tidak lagi di-fit pada seluruh dataset.",
            "SimpleImputer(strategy='median') dan StandardScaler() di-fit terpisah pada X_int_train dan X_train_full.",
            "Deteksi otomatis kolom ID/leakage (suggest_id_columns) mencegah akurasi semu akibat kolom indeks.",
            "Fungsi transform_new_dataframe menjamin data simulasi & batch CSV memakai pipeline yang persis sama."
        ],
        accent=BLUE,
    )
    add_card(
        s4, 6.80, 3.15, 5.95, 3.70,
        "Validasi Fitness: 3-Fold CV vs Holdout 16%",
        [
            "Holdout 16% (80–120 baris) rentan fluktuasi acak sehingga subset bisa overfit terhadap satu split kecil.",
            "Default AHGA-SA Studio memakai 3-Fold Stratified/Standard CV di dalam D_train_full (test set tetap 100% unseen).",
            "Opsi Holdout 16% tetap tersedia di Tab 2 untuk eksperimen cepat pada dataset berukuran sangat besar."
        ],
        accent=GREEN,
    )
    set_notes(s4, "Tekankan zero data leakage: encoder, imputer, scaler tidak pernah melihat test set; 3-Fold CV memberi generalisasi yang jauh lebih stabil.")

    # ------------------------------------------------------------------
    # SLIDE 5: ARSITEKTUR MODULAR APLIKASI
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, BG_LIGHT)
    add_header(s5, "Arsitektur Modular AHGA-SA Studio", "Pemisahan logika komputasi dan antarmuka Streamlit 1.67 yang responsif", 5)

    add_card(
        s5, 0.55, 1.35, 3.85, 2.55,
        "ahga_engine.py (Core ML)",
        [
            "5 dataset bawaan + generator sintetis.",
            "Diagnosis otomatis & protokol zero-leakage.",
            "GA, SA, AHGA-SA + FitnessEvaluator.",
            "Auto-benchmark 4 model, SHAP, & ekspor joblib."
        ],
        accent=BLUE,
    )
    add_card(
        s5, 4.72, 1.35, 3.85, 2.55,
        "streamlit_app.py (UI 4 Tab)",
        [
            "Native badges progres real-time (badge_slot).",
            "@st.fragment mengisolasi EDA & simulator.",
            "@st.cache_data mencegah hitung ulang SHAP.",
            "Semua plot Plotly interaktif (theme='streamlit')."
        ],
        accent=SKY,
    )
    add_card(
        s5, 8.90, 1.35, 3.85, 2.55,
        "config.toml & Testing",
        [
            "Tema dual-mode dense-dashboard (terang/gelap).",
            "tests/test_ahga_studio.py (4/4 unit test lulus).",
            "Terverifikasi live lewat Streamlit Agent API.",
            "Zero warning PyArrow/widget state."
        ],
        accent=GREEN,
    )

    add_table(
        s5, 0.55, 4.15, 12.20, 2.75,
        ["Tab", "Panel Kendali (Atas)", "Keluaran Analitis & Aksi (Bawah)"],
        [
            ["1. Eksplorasi & Diagnosis", "Sumber data (5 bawaan / CSV), target y, buang ID", "KPI (n, p, missing, |r|>0,8), distribusi target, plot X vs y, heatmap, rekomendasi"],
            ["2. Seleksi Fitur (AHGA-SA)", "Tugas, evaluator, fitness, 3-Fold CV, λ, N, Cr, Mr, T0, α", "Metric sparkline, kurva konvergensi, dinamika fitur, peta biner, tabel 4 metode"],
            ["3. Benchmark & Tuning", "Subset terpilih, model, manual / GridSearchCV", "Leaderboard 4 model, tabel ablasi 2-lapis, grafik garis aktual vs prediksi, ROC/residual"],
            ["4. Interpretabilitas & Simulasi", "Input what-if numerik/kategorik, unggah batch CSV", "Prediksi real-time, batch inference CSV, unduh .joblib & .md, SHAP bar + impact plot"],
        ],
        font_size=11,
    )
    set_notes(s5, "Tunjukkan bagaimana pemisahan ahga_engine.py dan streamlit_app.py membuat kode bersih, bisa diuji unit test, dan cepat di browser.")

    # ------------------------------------------------------------------
    # SLIDE 6: 5 DATASET & VISUALISASI EDA (TAB 1)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, BG_LIGHT)
    add_header(s6, "Tab 1: Eksplorasi & Diagnosis 5 Dataset Lintas Domain", "Deteksi otomatis tugas, ketimpangan kelas, multikolinearitas, dan model awal", 6)

    add_table(
        s6, 0.55, 1.30, 5.95, 3.35,
        ["Dataset", "n / p", "Tugas", "Model & Fitness"],
        [
            ["1. Kesehatan / IoMT", "600 / 22", "Klasifikasi", "XGBoost (F1-Macro)"],
            ["2. Risiko Kredit", "800 / 20", "Klasifikasi", "XGBoost (Accuracy)"],
            ["3. Manufaktur Kimia", "500 / 24", "Regresi", "SVR RBF (-RMSE)"],
            ["4. Energi Bangunan", "650 / 18", "Regresi", "XGBoost (-RMSE)"],
            ["5. Diagnostik Medis*", "569 / 30", "Klasifikasi", "XGBoost (Accuracy)"],
        ],
        font_size=10.5,
    )
    add_card(
        s6, 0.55, 4.85, 5.95, 2.05,
        "Catatan Diagnosis Otomatis",
        [
            "*Dataset 5 adalah data klinis nyata Wisconsin Breast Cancer (44 pasang fitur |r| > 0,80).",
            "Dataset 1 terdeteksi imbalanced (16,8% minoritas) sehingga fitness otomatis beralih ke F1-Macro."
        ],
        accent=BLUE,
    )
    add_picture_fit(s6, ASSETS_DIR / "01_visualisasi_eda_5_dataset.png", 6.68, 1.25, 6.10, 5.75)
    set_notes(s6, "Tampilkan distribusi target dan hubungan prediktor terkuat (boxplot untuk klasifikasi, scatter + kurva kuadratik untuk regresi).")

    # ------------------------------------------------------------------
    # SLIDE 7: HASIL SELEKSI FITUR (TAB 2)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, BG_LIGHT)
    add_header(s7, "Tab 2: Komparasi Seleksi Fitur (3-Fold CV, Seed 42)", "AHGA-SA memangkas 50,0%–61,1% fitur dan unggul di regresi non-linear sejak Lapis-1", 7)

    add_table(
        s7, 0.50, 1.30, 6.20, 4.05,
        ["Dataset", "Baseline", "GA Murni", "SA Murni", "AHGA-SA"],
        [
            ["1. IoMT (F1%)", "86,29 (22)", "84,19 (14)", "89,72 (13)", "84,95 (10 · -54,5%)"],
            ["2. Kredit (F1%)", "76,04 (20)", "80,66 (11)", "83,46 (11)", "80,29 (8 · -60,0%)"],
            ["3. Kimia (RMSE)", "2,4155 (24)", "3,4853 (13)", "2,5893 (21)", "2,2784 (11 · -54,2%)"],
            ["4. Energi (RMSE)", "13,1676 (18)", "21,3762 (11)", "13,0378 (12)", "12,4310 (7 · -61,1%)"],
            ["5. Medis (F1%)", "97,16 (30)", "94,29 (12)", "97,16 (18)", "94,29 (15 · -50,0%)"],
        ],
        font_size=10,
    )
    add_card(
        s7, 0.50, 5.50, 6.20, 1.45,
        "Temuan Utama Lapis-1 (Tanpa Tuning)",
        [
            "Pada Kimia & Energi, AHGA-SA mengalahkan Baseline, GA, dan SA sekaligus dengan reduksi fitur 54,2% & 61,1%.",
            "Pada Kredit, AHGA-SA menaikkan F1-Macro +4,25 poin dan memangkas 60% fitur (waktu latih 113,7 → 53,1 ms)."
        ],
        accent=GREEN, bg=SOFT_GREEN, body_size=11,
    )
    add_picture_fit(s7, ASSETS_DIR / "02_bukti_konvergensi_dan_performa_5_dataset.png", 6.82, 1.25, 6.00, 5.75)
    set_notes(s7, "Angka di dalam kurung adalah jumlah fitur aktif. Soroti grafik konvergensi dan pemangkasan fitur tahap-2 di kanan.")

    # ------------------------------------------------------------------
    # SLIDE 8: TEROBOSAN OPTIMASI 2-LAPIS REGRESI NON-LINEAR
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, BG_LIGHT)
    add_header(s8, "Terobosan Optimasi Dua Lapis pada Regresi Non-Linear", "Perbandingan nyata sebelum vs. sesudah revisi pada Manufaktur Kimia & Energi Bangunan", 8)

    add_kpi_tile(s8, 0.55, 1.35, 3.00, 1.65, "Kimia: Penurunan RMSE", "-63,7%", "2,4155 → 2,2784 (L1) → 0,8762 (L2)", GREEN)
    add_kpi_tile(s8, 3.70, 1.35, 2.95, 1.65, "Kimia: R² Test Set", "0,9889", "Naik dari 0,9154 (AIC 224,4 → -4,44)", BLUE)
    add_kpi_tile(s8, 6.80, 1.35, 2.95, 1.65, "Energi: Reduksi Fitur", "-61,1%", "18 → 7 fitur (RMSE 13,17 → 11,16)", GREEN)
    add_kpi_tile(s8, 9.90, 1.35, 2.85, 1.65, "Energi: R² Test Set", "0,9551", "Naik dari 0,9375 (AIC 706,2 → 641,1)", BLUE)

    add_table(
        s8, 0.55, 3.25, 12.20, 2.50,
        ["Studi Kasus", "Tahap Optimasi", "Fitur", "RMSE", "MAE", "R² Score", "AIC"],
        [
            ["3. Manufaktur Kimia (SVR RBF)", "Baseline (Semua Fitur, Default)", "24", "2,4155", "1,4547", "0,9154", "224,38"],
            ["3. Manufaktur Kimia (SVR RBF)", "Lapis-1: AHGA-SA (Default Params)", "11 (-54,2%)", "2,2784", "1,4783", "0,9248", "186,69"],
            ["3. Manufaktur Kimia (SVR RBF)", "Lapis-2: AHGA-SA + Tuned (C=25, γ=0,01)", "11 (-54,2%)", "0,8762", "0,7049", "0,9889", "-4,44"],
            ["4. Energi Bangunan (XGBoost)", "Baseline (Semua Fitur, Default)", "18", "13,1676", "10,1852", "0,9375", "706,22"],
            ["4. Energi Bangunan (XGBoost)", "Lapis-1: AHGA-SA (Default Params)", "7 (-61,1%)", "12,4310", "9,8490", "0,9443", "669,25"],
            ["4. Energi Bangunan (XGBoost)", "Lapis-2: AHGA-SA + Tuned (n=150, d=3, lr=0,1)", "7 (-61,1%)", "11,1570", "9,1243", "0,9551", "641,14"],
        ],
        font_size=11,
    )
    add_card(
        s8, 0.55, 5.95, 12.20, 1.00,
        "Kesimpulan Ablasi",
        [
            "Di prototipe awal RMSE regresi memburuk saat fitur dipangkas; di AHGA-SA Studio, Lapis-1 dan Lapis-2 bersinergi menurunkan error sekaligus memangkas >54% dimensi."
        ],
        accent=GREEN, bg=SOFT_GREEN, body_size=11.5,
    )
    set_notes(s8, "Slide kunci untuk membuktikan nilai revisi dashboard: ablasi 3 tahap menunjukkan peningkatan nyata dari Baseline ke Lapis-1 dan Lapis-2.")

    # ------------------------------------------------------------------
    # SLIDE 9: AUTO-BENCHMARK 4 MODEL (TAB 3)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, BG_LIGHT)
    add_header(s9, "Nilai Tambah Auto-Benchmark 4 Model (Tab 3)", "Mengapa menguji 4 kandidat algoritma di atas subset AHGA-SA menghasilkan model terbaik", 9)

    add_table(
        s9, 0.55, 1.35, 12.20, 3.10,
        ["Dataset", "Model Evaluator Awal", "Pemenang Auto-Benchmark", "Fitur", "Metrik Utama vs. Baseline", "AUC / R²", "Waktu Latih"],
        [
            ["1. Kesehatan / IoMT", "XGBoost (F1 84,95%)", "Random Forest Classifier", "10", "F1 87,70% (vs. 86,29%)", "93,60%", "222,1 ms"],
            ["2. Risiko Kredit", "XGBoost (F1 80,29%)", "SVC (Kernel RBF)", "8", "F1 86,94% (vs. 76,04%)", "94,47%", "37,6 ms (3,0× cepat)"],
            ["3. Manufaktur Kimia", "SVR Default (RMSE 2,28)", "Ridge / SVR Tuned", "11", "RMSE 0,9366 / 0,8762", "0,9889", "0,9 / 12,1 ms"],
            ["4. Energi Bangunan", "XGBoost (RMSE 12,43)", "Ridge Regression", "7", "RMSE 5,8718 (vs. 13,17)", "0,9876", "0,7 ms"],
            ["5. Diagnostik Medis", "XGBoost (F1 94,29%)", "SVC (Kernel RBF)", "15", "F1 97,19% (vs. 97,16%)", "99,54%", "12,3 ms (7,7× cepat)"],
        ],
        font_size=11,
    )
    add_card(
        s9, 0.55, 4.70, 5.95, 2.15,
        "Insight: Risiko Kredit (+10,90 Poin F1)",
        [
            "Setelah 60% fitur derau dibuang AHGA-SA (20 → 8 fitur), SVC kernel RBF menjadi sangat akurat: F1-Macro melonjak dari 76,04% (Baseline) menjadi 86,94%, Accuracy 90,62%, AUC 94,47%."
        ],
        accent=BLUE,
    )
    add_card(
        s9, 6.80, 4.70, 5.95, 2.15,
        "Insight: Diagnostik Medis (7,7× Lebih Cepat)",
        [
            "Pada 15 fitur inti AHGA-SA (reduksi 50%), SVC kernel RBF melampaui F1-Macro & MCC Baseline 30-fitur (97,19% vs. 97,16%; MCC 0,9439) hanya dalam 12,3 ms vs. 94,7 ms."
        ],
        accent=GREEN, bg=SOFT_GREEN,
    )
    set_notes(s9, "Auto-benchmark mencegah pengguna terpaku pada satu evaluator. Subset bersih hasil AHGA-SA sering membuka potensi maksimal algoritma lain seperti SVC RBF atau Ridge.")

    # ------------------------------------------------------------------
    # SLIDE 10: DIAGNOSTIK PREDIKSI & KURVA REGRESI
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, BG_LIGHT)
    add_header(s10, "Tab 3: Diagnostik Visual Prediksi Pasca-Tuning", "Validasi visual pada held-out test set: Confusion Matrix, ROC, dan Kurva Garis Regresi", 10)

    add_picture_fit(s10, ASSETS_DIR / "03_diagnostik_prediksi_tuned_5_dataset.png", 0.50, 1.25, 7.80, 5.80)
    add_card(
        s10, 8.50, 1.35, 4.25, 2.65,
        "Diagnostik Klasifikasi",
        [
            "Confusion Matrix dengan opsi normalisasi recall per kelas.",
            "Kurva Probabilitas & ROC AUC-ROC (mencapai 94,85% IoMT, 94,47% Kredit, 99,54% Medis).",
            "Filter interaktif prediksi yang meleset untuk audit kesalahan."
        ],
        accent=BLUE,
    )
    add_card(
        s10, 8.50, 4.20, 4.25, 2.75,
        "Diagnostik Regresi Non-Linear",
        [
            "Grafik Garis Aktual vs Prediksi dilengkapi RangeSlider & urutan nilai aktual.",
            "Kurva Respons Non-Linear per fitur terpilih (memperlihatkan kelengkungan SVR/XGB).",
            "Grafik garis galat residual, distribusi error, serta metrik AIC & BIC."
        ],
        accent=GREEN,
    )
    set_notes(s10, "Tunjukkan kesesuaian garis prediksi terhadap nilai aktual pada Dataset 3 (R2=0,9889) dan Dataset 4 (R2=0,9551).")

    # ------------------------------------------------------------------
    # SLIDE 11: INTERPRETABILITAS SHAP & DEPLOYMENT (TAB 4)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, BG_LIGHT)
    add_header(s11, "Tab 4: Interpretabilitas SHAP, Simulasi & Deployment", "Menjelaskan fitur dominan sekaligus menyediakan inferensi batch & ekspor model", 11)

    add_picture_fit(s11, ASSETS_DIR / "04_kontribusi_fitur_terpilih_5_dataset.png", 0.50, 1.25, 7.60, 5.80)
    add_card(
        s11, 8.30, 1.35, 4.45, 2.65,
        "Atribusi Fitur Dominan (SHAP)",
        [
            "IoMT: Durasi_Sesi (20,1%), Body_Temp (12,8%).",
            "Kredit: Indikator_A (35,5%), Pendapatan_Bulanan (19,6%).",
            "Kimia: Rasio_Refluks (22,4%), Kelembaban_Ruang (20,6%).",
            "Energi: Radiasi_Matahari_Wm2 (35,2%).",
            "Medis: worst radius (40,9%), mean concavity (12,5%)."
        ],
        accent=BLUE, body_size=11.5,
    )
    add_card(
        s11, 8.30, 4.20, 4.45, 2.75,
        "Fitur Operasional Siap Pakai",
        [
            "Simulator What-If dalam @st.fragment (mendukung input numerik & dropdown kategorik asli).",
            "Prediksi Batch CSV: Unggah sampel baru tanpa target dan unduh hasil + confidence.",
            "Ekspor Pipeline (.joblib) berisi encoder, imputer, scaler, indeks fitur, & model tertuning."
        ],
        accent=GREEN, bg=SOFT_GREEN, body_size=11.5,
    )
    set_notes(s11, "Tab 4 tidak hanya berhenti pada SHAP, tetapi langsung menyediakan inferensi batch CSV dan ekspor file .joblib siap produksi.")

    # ------------------------------------------------------------------
    # SLIDE 12: KESIMPULAN & PENGEMBANGAN LANJUTAN
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, BG_LIGHT)
    add_header(s12, "Kesimpulan & Rencana Pengembangan", "Ringkasan capaian empiris AHGA-SA Studio dan arah riset selanjutnya", 12)

    add_card(
        s12, 0.55, 1.35, 6.00, 3.60,
        "Capaian Utama Penelitian",
        [
            "Reduksi dimensi 50,0%–61,1% pada seluruh 5 dataset dengan protokol 100% bebas kebocoran data.",
            "Keunggulan nyata di regresi non-linear: RMSE Kimia turun 63,7% (2,4155 → 0,8762; R² = 0,9889); RMSE Energi turun ke 11,1570 (R² = 0,9551).",
            "Auto-benchmark 4 model mengangkat F1-Macro Kredit ke 86,94% (SVC RBF) dan Medis ke 97,19% (7,7× lebih cepat).",
            "Terverifikasi lewat 4/4 unit test dan 6 skenario interaksi live Streamlit Agent API tanpa error."
        ],
        accent=GREEN, bg=SOFT_GREEN,
    )
    add_card(
        s12, 6.80, 1.35, 5.95, 3.60,
        "Saran Pengembangan Lanjutan",
        [
            "Optimasi multi-objektif berbasis Pareto front (NSGA-II + SA) agar pengguna dapat memilih trade-off akurasi vs. jumlah fitur.",
            "Validasi silang bersarang (nested CV) multi-seed dengan uji signifikansi statistik Wilcoxon.",
            "Ekspansi ke dataset nyata berdimensi sangat tinggi (p > 500) menggunakan evaluasi paralel terdistribusi."
        ],
        accent=BLUE,
    )
    add_card(
        s12, 0.55, 5.20, 12.20, 1.65,
        "Terima Kasih — Sesi Tanya Jawab & Demo Langsung",
        [
            "Proyek: ahga-sa-studio (ahga_engine.py, streamlit_app.py, paper_ahga_sa_studio.tex, Presentasi_AHGA_SA_Studio.pptx).",
            "Jalankan demo: streamlit run streamlit_app.py --server.port 8501"
        ],
        accent=NAVY, bg=SOFT_BLUE,
    )
    set_notes(s12, "Ringkas poin kemenangan kuantitatif dan tutup dengan undangan demo langsung aplikasi Streamlit.")

    prs.save(str(OUT_PPTX))
    print("Saved presentation:", OUT_PPTX)


if __name__ == "__main__":
    build_presentation()
