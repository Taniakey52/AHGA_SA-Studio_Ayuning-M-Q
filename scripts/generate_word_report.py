"""Generate formal black-text, TOC-enabled, SPOK-humanized Word report (.docx)."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_DIR / "hasil_pembuktian_ahgasa"
OUT_DOCX = PROJECT_DIR / "Laporan_AHGA_SA_Studio.docx"

BLACK = RGBColor(0x00, 0x00, 0x00)


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 75, bottom: int = 75, left: int = 100, right: int = 100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_academic_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_page_number_to_run(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def enable_auto_update_fields(doc: Document) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        uf = OxmlElement("w:updateFields")
        uf.set(qn("w:val"), "true")
        settings.append(uf)


def setup_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    # Configure native Word Heading 1, 2, 3 in pure black Times New Roman
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(14)
    h1.font.bold = True
    h1.font.color.rgb = BLACK
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.line_spacing = 1.3
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(12)
    h2.font.bold = True
    h2.font.color.rgb = BLACK
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(4)
    h2.paragraph_format.line_spacing = 1.3
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    h3.font.name = "Times New Roman"
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.italic = True
    h3.font.color.rgb = BLACK
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.space_before = Pt(8)
    h3.paragraph_format.space_after = Pt(3)
    h3.paragraph_format.line_spacing = 1.3
    h3.paragraph_format.keep_with_next = True

    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.5)
        sec.different_first_page_header_footer = True

        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hdr.add_run("AHGA-SA Studio — Laporan Proyek Komputasi Statistika Intensif")
        hr.font.name = "Times New Roman"
        hr.font.size = Pt(9.5)
        hr.font.italic = True
        hr.font.color.rgb = BLACK

        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = ftr.add_run()
        fr.font.name = "Times New Roman"
        fr.font.size = Pt(11)
        fr.font.color.rgb = BLACK
        add_page_number_to_run(fr)


def add_chapter_heading(doc: Document, text: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run(text.upper())
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = BLACK


def add_sub_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = BLACK


def add_sub_sub_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 3")
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.italic = True
    r.font.color.rgb = BLACK


def add_body_para(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.85)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK


def add_numbered_item(doc: Document, num_str: str, body: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.85)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.line_spacing = 1.45
    p.paragraph_format.space_after = Pt(4)
    r_num = p.add_run(f"{num_str} ")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(12)
    r_num.font.color.rgb = BLACK
    r_body = p.add_run(body)
    r_body.font.name = "Times New Roman"
    r_body.font.size = Pt(12)
    r_body.font.color.rgb = BLACK


def add_toc_page(doc: Document) -> None:
    doc.add_page_break()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(14)
    rt = p_title.add_run("DAFTAR ISI")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(14)
    rt.font.bold = True
    rt.font.color.rgb = BLACK

    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.space_after = Pt(8)
    run = p_toc.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.color.rgb = BLACK

    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin" w:dirty="true"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)

    r_hint = p_toc.add_run(
        "[Daftar Isi otomatis terhubung dengan Heading 1–3. Saat membuka file ini di Microsoft Word, "
        "klik 'Yes' pada kotak dialog Update Fields atau tekan Ctrl+A lalu F9 untuk memunculkan nomor halaman.]"
    )
    r_hint.font.name = "Times New Roman"
    r_hint.font.size = Pt(10.5)
    r_hint.font.italic = True
    r_hint.font.color.rgb = BLACK

    run_end = p_toc.add_run()
    run_end._r.append(fldChar3)


def add_formula_block(doc: Document, formula: str, eq_num: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Cm(13.2)
    c1.width = Cm(2.0)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(4)
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(formula)
    r0.font.name = "Cambria Math"
    r0.font.size = Pt(11.5)
    r0.font.italic = True
    r0.font.color.rgb = BLACK

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(4)
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11.5)
    r1.font.color.rgb = BLACK


def add_code_block(doc: Document, code_lines: list[str], font_pt: float = 9.5) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(15.2)
    set_cell_shading(cell, "F5F5F5")
    set_cell_margins(cell, top=90, bottom=90, left=120, right=120)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:left w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("\n".join(code_lines))
    r.font.name = "Consolas"
    r.font.size = Pt(font_pt)
    r.font.color.rgb = BLACK


def add_full_source_listing(doc: Document, heading_text: str, file_path: Path, chunk_size: int = 38) -> None:
    add_sub_sub_heading(doc, heading_text)
    raw_lines = file_path.read_text(encoding="utf-8").splitlines()
    numbered = [f"{i:4d} | {line}" for i, line in enumerate(raw_lines, start=1)]
    for start in range(0, len(numbered), chunk_size):
        chunk = numbered[start : start + chunk_size]
        add_code_block(doc, chunk, font_pt=7.8)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)


def add_academic_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_pt: float = 9.5,
) -> None:
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(4)
    cap_p.paragraph_format.keep_with_next = True
    rc = cap_p.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.font.bold = True
    rc.font.color.rgb = BLACK

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_academic_borders(tbl)

    hdr_row = tbl.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[j])
        set_cell_shading(cell, "E5E7EB")
        set_cell_margins(cell, top=75, bottom=75, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = BLACK

    for i, rdata in enumerate(rows, start=1):
        row = tbl.rows[i]
        prevent_row_split(row)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[j])
            set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)
            r.font.color.rgb = BLACK
            if "AHGA-SA" in val or "SVC (Kernel RBF)" in val or "0,8762" in val:
                r.font.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, max_width_cm: float = 14.6) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_width_cm / (iw / 96 * 2.54), 19.0 / (ih / 96 * 2.54))
    width_cm = min(max_width_cm, (iw / 96 * 2.54) * ratio)
    if ih > iw * 1.15:
        width_cm = min(width_cm, 13.5)

    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.font.italic = True
    rc.font.color.rgb = BLACK


def build_report() -> None:
    with (ASSETS_DIR / "verified_summary.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    with (ASSETS_DIR / "param_sensitivity.json").open(encoding="utf-8") as f:
        sens = json.load(f)

    doc = Document()
    enable_auto_update_fields(doc)
    setup_styles(doc)

    # =========================================================================
    # HALAMAN SAMPUL (COVER PAGE — HITAM SEMUA)
    # =========================================================================
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(24)
    p_top.paragraph_format.space_after = Pt(30)
    rt = p_top.add_run("LAPORAN PROYEK KOMPUTASI STATISTIKA INTENSIF")
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(13)
    rt.font.bold = True
    rt.font.color.rgb = BLACK

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(14)
    p_title.paragraph_format.line_spacing = 1.35
    r_ti = p_title.add_run(
        "PENGEMBANGAN DASHBOARD OPTIMASI DUA LAPIS AHGA-SA STUDIO\n"
        "UNTUK SELEKSI FITUR METAHEURISTIK DAN PEMODELAN\n"
        "PREDIKTIF NON-LINEAR LINTAS DOMAIN"
    )
    r_ti.font.name = "Times New Roman"
    r_ti.font.size = Pt(15)
    r_ti.font.bold = True
    r_ti.font.color.rgb = BLACK

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(56)
    rs = p_sub.add_run(
        "Studi Komparatif Algoritma Genetika, Simulated Annealing, dan\n"
        "Adaptive Hybrid Genetic Algorithm–Simulated Annealing dengan Protokol Bebas Kebocoran Data"
    )
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(12)
    rs.font.italic = True
    rs.font.color.rgb = BLACK

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_by.paragraph_format.space_after = Pt(6)
    rb = p_by.add_run("Disusun Oleh:")
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(12)
    rb.font.color.rgb = BLACK

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(92)
    ra = p_auth.add_run("Ayuning Maretania Q.")
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(13)
    ra.font.bold = True
    ra.font.color.rgb = BLACK

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dept.paragraph_format.line_spacing = 1.35
    rd = p_dept.add_run(
        "DEPARTEMEN STATISTIKA\n"
        "FAKULTAS SAINS DAN ANALITIKA DATA\n"
        "INSTITUT TEKNOLOGI SEPULUH NOPEMBER\n"
        "SURABAYA\n"
        "2026"
    )
    rd.font.name = "Times New Roman"
    rd.font.size = Pt(12.5)
    rd.font.bold = True
    rd.font.color.rgb = BLACK

    # =========================================================================
    # DAFTAR ISI (OTOMATIS TERHUBUNG HEADING 1-3)
    # =========================================================================
    add_toc_page(doc)

    # =========================================================================
    # RINGKASAN
    # =========================================================================
    add_chapter_heading(doc, "RINGKASAN")
    add_body_para(
        doc,
        "Data hasil rekaman sensor maupun catatan transaksi sering kali memuat puluhan kolom variabel. Tidak "
        "semua kolom tersebut membawa informasi baru bagi pemodelan. Sebagian kolom hanya mengulang informasi dari "
        "kolom lain, sedangkan sebagian lagi berupa angka acak pengganggu. Penulis merancang aplikasi web bernama "
        "AHGA-SA Studio dengan Python dan Streamlit untuk menyaring variabel inti tersebut sekaligus menyetel "
        "parameter model prediksi dalam satu alur kerja.",
    )
    add_body_para(
        doc,
        "Aplikasi ini membagi proses kerja menjadi empat halaman tab. Pengguna dapat memeriksa struktur data di Tab 1, "
        "membandingkan algoritma Genetic Algorithm (GA), Simulated Annealing (SA), dan Adaptive Hybrid Genetic "
        "Algorithm–Simulated Annealing (AHGA-SA) di Tab 2, menyetel hyperparameter serta membandingkan empat model "
        "prediktif di Tab 3, lalu menjalankan simulasi serta melihat kontribusi SHAP di Tab 4. Pengujian pada lima "
        "dataset lintas bidang menunjukkan penurunan jumlah fitur sebesar 50,0% sampai 61,1%. Pada kasus regresi "
        "manufaktur kimia, galat RMSE turun 63,7% dari 2,4155 menjadi 0,8762 dengan nilai R² sebesar 0,9889. Pada "
        "data risiko kredit dan data medis Wisconsin, model SVC kernel RBF yang memakai subset terpilih AHGA-SA "
        "mencapai skor F1-Macro 86,94% dan 97,19% dengan waktu pelatihan yang jauh lebih singkat.",
    )

    # =========================================================================
    # BAB I: PENDAHULUAN
    # =========================================================================
    add_chapter_heading(doc, "BAB I PENDAHULUAN")
    add_sub_heading(doc, "1.1 Latar Belakang")
    add_body_para(
        doc,
        "Basis data modern pada bidang kesehatan, perbankan, industri kimia, dan energi bangunan umumnya merekam "
        "banyak peubah penjelas sekaligus. Peneliti sering memasukkan seluruh kolom tersebut langsung ke dalam model "
        "pembelajaran mesin dengan harapan akurasi akan meningkat. Dalam praktiknya, langkah itu justru kerap "
        "menurunkan ketepatan prediksi saat model menguji data baru. Dua variabel yang saling berkorelasi kuat akan "
        "membuat bobot estimasi menjadi tidak stabil, sementara kolom yang berisi derau acak memicu model menghafal "
        "pola semu pada data latih (Guyon & Elisseeff, 2003; Chandrashekar & Sahin, 2014).",
    )
    add_body_para(
        doc,
        "Masalah dimensi yang terlalu lebar dapat ditangani dengan membuang variabel yang tidak relevan tanpa "
        "mengubah makna asli variabel tersisa. Pendekatan ini dikenal sebagai seleksi fitur dan berbeda dari metode "
        "ekstraksi seperti Principal Component Analysis (PCA) yang melebur seluruh kolom menjadi komponen baru (Liu "
        "& Yu, 2005). Metode seleksi berjenis wrapper menilai setiap kombinasi fitur secara langsung memakai kinerja "
        "model target, sehingga lebih peka terhadap interaksi antar-variabel. Namun, jumlah kombinasi yang harus "
        "diperiksa tumbuh secara eksponensial sebesar 2^p - 1 untuk p variabel, sehingga pencarian tuntas mustahil "
        "dikerjakan secara manual (Kohavi & John, 1997; Xue dkk., 2016).",
    )
    add_body_para(
        doc,
        "Peneliti banyak mengandalkan algoritma pencarian metaheuristik untuk menelusuri ruang kombinasi fitur tersebut. "
        "Algoritma Genetika (GA) memiliki keunggulan pada penelusuran banyak kandidat solusi secara serentak lewat "
        "persilangan kromosom, tetapi kurang lincah saat menyempurnakan perubahan satu fitur di wilayah optimum lokal "
        "(Holland, 1992). Sebaliknya, Simulated Annealing (SA) cermat menguji tetangga terdekat dari satu titik aktif "
        "dan berani menerima langkah mundur sementara agar lolos dari jebakan lokal, namun berjalan lamban pada data "
        "berdimensi lebar (Kirkpatrick dkk., 1983). Alzughaibi dkk. (2026) memadukan kekuatan keduanya dalam kerangka "
        "Adaptive Hybrid Genetic Algorithm–Simulated Annealing (AHGA-SA) untuk menyaring fitur lalu lintas jaringan IoT "
        "dan berhasil menekan jumlah fitur hingga lebih dari 70%.",
    )
    add_body_para(
        doc,
        "Penerapan kerangka AHGA-SA dalam bentuk skrip kode terpisah menyisakan kendala saat dipakai langsung untuk "
        "kebutuhan analisis lintas bidang. Pada prototipe awal dashboard proyek ini, perhitungan nilai fitness hanya "
        "menggunakan satu potongan validasi berukuran 16% dan populasi awal acak murni. Kondisi tersebut menyebabkan "
        "algoritma sempat kehilangan fitur penting pada kasus regresi non-linear, sehingga galat RMSE malah meningkat "
        "dibanding model tanpa seleksi. Pengkodean kolom kategori juga sempat berjalan sebelum pemisahan data uji, "
        "yang berisiko membocorkan informasi distribusi data. Pengguna di lapangan membutuhkan dashboard interaktif "
        "yang memperbaiki ketangguhan seleksi pada regresi non-linear, menjaga isolasi data uji, mengadu beberapa "
        "algoritma prediktif sekaligus, serta menyediakan sarana ekspor model siap pakai.",
    )

    add_sub_heading(doc, "1.2 Rumusan Masalah")
    add_body_para(
        doc,
        "Penulis merumuskan empat permasalahan pokok dalam pengembangan dashboard ini:",
        indent=False,
    )
    add_numbered_item(
        doc, "1.",
        "Bagaimana menyusun alur dashboard terpadu yang dapat mengenali jenis tugas pemodelan secara otomatis sambil "
        "menjaga seluruh proses praproses terbebas dari kebocoran data uji?"
    )
    add_numbered_item(
        doc, "2.",
        "Bagaimana memodifikasi mekanisme AHGA-SA agar mampu mempertahankan atau meningkatkan kinerja prediksi pada "
        "tugas klasifikasi maupun regresi non-linear dengan jumlah fitur yang jauh lebih ringkas?"
    )
    add_numbered_item(
        doc, "3.",
        "Bagaimana pengaruh perubahan parameter kontrol—seperti ukuran populasi, laju mutasi, laju pendinginan, "
        "bobot parsimoni, dan protokol validasi—terhadap akurasi, galat prediksi, dan persentase reduksi fitur?"
    )
    add_numbered_item(
        doc, "4.",
        "Bagaimana mengemas hasil seleksi fitur dan penyetelan parameter agar dapat ditafsirkan melalui SHAP dan "
        "langsung dipakai memprediksi data baru?"
    )

    add_sub_heading(doc, "1.3 Tujuan dan Manfaat")
    add_body_para(
        doc,
        "Pengembangan AHGA-SA Studio bertujuan membangun aplikasi analitis yang memadukan seleksi fitur metaheuristik "
        "dan penyetelan hyperparameter secara berurutan dalam satu antarmuka web. Penambahan validasi silang tiga "
        "lipatan, penyimpanan cache bitmask, inisialisasi terpandu, serta penalti parsimoni ditujukan agar proses "
        "pencarian fitur berjalan lebih stabil. Mahasiswa dan praktisi statistika dapat memakai aplikasi ini untuk "
        "mengaudit dampak nyata optimasi model dari kondisi dasar hingga tahap inferensi data baru.",
    )

    # =========================================================================
    # BAB II: TINJAUAN PUSTAKA
    # =========================================================================
    add_chapter_heading(doc, "BAB II TINJAUAN PUSTAKA")
    add_sub_heading(doc, "2.1 Konsep Seleksi Fitur")
    add_body_para(
        doc,
        "Seleksi fitur bertugas memilih himpunan bagian S dari himpunan p variabel asal F agar model h_S memperoleh "
        "kesalahan generalisasi serendah mungkin dengan ukuran subset sekecil mungkin (Dash & Liu, 1997). Literatur "
        "mengelompokkan teknik ini ke dalam empat pendekatan. Pendekatan filter menyaring variabel berdasarkan "
        "statistik tunggal seperti korelasi Pearson atau Mutual Information tanpa melatih model target (Battiti, "
        "1994; Peng dkk., 2005). Pendekatan embedded menyatukan penyaringan fitur ke dalam fungsi penalti pelatihan "
        "model, misalnya pada regresi LASSO dan pohon gradien (Tibshirani, 1996; Chen & Guestrin, 2016).",
    )
    add_body_para(
        doc,
        "Pendekatan wrapper menggunakan akurasi atau galat model prediktif di data validasi untuk menilai tiap "
        "kandidat subset secara langsung (Kohavi & John, 1997). Cara ini sanggup menangkap interaksi non-linear "
        "antar-peubah, meski menuntut waktu hitung lebih lama. Pendekatan hibrida menggabungkan penyaring cepat di "
        "tahap pembuka untuk memangkas variabel tidak berguna, lalu melanjutkan pencarian subset akhir dengan "
        "algoritma wrapper (Saeys dkk., 2007).",
    )

    add_sub_heading(doc, "2.2 Genetic Algorithm dan Simulated Annealing")
    add_body_para(
        doc,
        "Genetic Algorithm mewakili setiap kombinasi fitur dalam bentuk deretan angka biner sepanjang p bit, di mana "
        "angka 1 menandakan fitur ikut dilatih dan 0 berarti fitur diabaikan (Siedlecki & Sklansky, 1989). Sebanyak N "
        "deretan membentuk populasi yang terus diperbarui lewat seleksi turnamen, pertukaran segmen gen (crossover) "
        "dengan peluang Cr, dan pembalikan bit acak dengan peluang Mr (Goldberg, 1989; Yang & Honavar, 1998). Tanpa "
        "penyimpanan solusi terbaik atau pencarian di sekitar titik tetangga, populasi GA terkadang lambat "
        "menuntaskan pemolesan akhir.",
    )
    add_body_para(
        doc,
        "Simulated Annealing meniru proses pendinginan logam cair menuju susunan kristal berenergi terendah "
        "(Kirkpatrick dkk., 1983). Pada tiap langkah, algoritma membalik satu bit dari solusi aktif x guna membentuk "
        "tetangga x'. Solusi tetangga langsung diterima bila skor fitness-nya lebih tinggi atau sama. Apabila skor "
        "tetangga sedikit turun sebesar selisih negatif Δf, peluang penerimaannya dihitung memakai aturan "
        "Boltzmann–Metropolis (Metropolis dkk., 1953) pada Persamaan (1):",
    )
    add_formula_block(doc, "P(terima) = min(1, exp(κ · Δf / T)),   T_{t+1} = α · T_t", "1")
    add_body_para(
        doc,
        "Simbol κ pada Persamaan (1) berfungsi menyetarakan skala selisih skor dengan suhu awal T_0, sedangkan α "
        "dalam rentang (0, 1) mengatur kecepatan pendinginan suhu T di setiap langkah (Aarts & Korst, 1989). Peluang "
        "penerimaan langkah menurun cukup besar saat suhu masih panas, lalu menyempit perlahan agar pencarian "
        "mengerucut ke titik puncak.",
    )

    add_sub_heading(doc, "2.3 Kerangka Hibrida AHGA-SA")
    add_body_para(
        doc,
        "Penggabungan pencarian populasi GA dengan perbaikan tetangga SA termasuk kategori hibrida memetik berkopling "
        "kuat (Raidl, 2006; Oh dkk., 2004; Kabir dkk., 2011). Alzughaibi dkk. (2026) merumuskan AHGA-SA melalui "
        "empat komponen utama: penyaringan awal memakai XGBoost, pembesaran ukuran turnamen secara adaptif saat suhu "
        "turun, pemolesan lokal SA pada setiap keturunan GA, serta pencarian dua tahap yang membatasi jumlah bit "
        "aktif di tahap kedua mengikuti ukuran subset terbaik tahap pertama.",
    )
    add_body_para(
        doc,
        "Penelitian rujukan Alzughaibi dkk. (2026) menguji metode tersebut pada tiga data deteksi intrusi jaringan "
        "IoT memakai pengklasifikasi tunggal XGBoost dan mencapai penyusutan dimensi di atas 72% dengan akurasi "
        "melebihi 97,9%. Pengujian tersebut juga membuktikan pentingnya membuang kolom identitas sejak awal agar "
        "evaluasi tidak menghasilkan akurasi semu akibat kebocoran data (Kaufman dkk., 2012). Proyek ini memperluas "
        "kerangka tersebut ke pemodelan regresi non-linear, menambah tiga algoritma pembanding di luar XGBoost, dan "
        "menyediakannya dalam bentuk aplikasi web interaktif.",
    )

    add_sub_heading(doc, "2.4 Model Prediktif Non-Linear dan Interpretabilitas SHAP")
    add_body_para(
        doc,
        "Pemodelan data nyata sering membutuhkan algoritma yang sanggup membaca hubungan melengkung dan interaksi "
        "antar-peubah. Proyek ini memakai empat keluarga algoritma untuk klasifikasi maupun regresi: Support Vector "
        "Machine (SVC dan SVR) berkernel Radial Basis Function (RBF) yang memetakan data ke ruang berdimensi tinggi "
        "dengan batas margin atau tabung toleransi epsilon (Cortes & Vapnik, 1995; Drucker dkk., 1997; Smola & "
        "Schölkopf, 2004), Extreme Gradient Boosting (XGBoost) yang menumpuk pohon residu berpenalti L1/L2 (Chen & "
        "Guestrin, 2016), Random Forest yang merata-ratakan banyak pohon bootstrap acak (Breiman, 2001), serta model "
        "linier berregularisasi L2 berupa Logistic Regression dan Ridge Regression (Hoerl & Kennard, 1970).",
    )
    add_body_para(
        doc,
        "Untuk menjelaskan peran setiap fitur terpilih terhadap hasil prediksi, sistem menghitung nilai SHapley "
        "Additive exPlanations (SHAP) yang berasal dari teori nilai Shapley (Shapley, 1953; Lundberg & Lee, 2017). "
        "Nilai SHAP membagi selisih antara prediksi aktual dan nilai dasar rata-rata ke tiap variabel secara adil "
        "berdasarkan kontribusinya di seluruh kombinasi fitur.",
    )

    # =========================================================================
    # BAB III: METODOLOGI
    # =========================================================================
    add_chapter_heading(doc, "BAB III METODOLOGI")
    add_sub_heading(doc, "3.1 Alur Program")
    add_body_para(
        doc,
        "Penulis membagi kode aplikasi ke dalam dua berkas utama agar logika perhitungan statistika terpisah bersih "
        "dari antarmuka pengguna. Modul ahga_engine.py menampung generator dataset, fungsi diagnosis, pemisahan data, "
        "evaluator fitness, ketiga algoritma metaheuristik, auto-benchmark, penghitungan SHAP, dan pengemasan bundel "
        "model. Berkas streamlit_app.py menangani tata letak empat tab, cache antarmuka (@st.cache_data), fragmen "
        "parsial (@st.fragment), dan grafik interaktif Plotly. Pengaturan tema terang dan gelap diletakkan di berkas "
        ".streamlit/config.toml.",
    )
    add_body_para(
        doc,
        "Alur eksekusi di dalam aplikasi berjalan berurutan dari Tab 1 sampai Tab 4. Pengguna memilih salah satu dari "
        "lima dataset bawaan atau mengunggah berkas CSV sendiri di Tab 1, lalu menentukan kolom target y dan membuang "
        "kolom identitas yang terdeteksi otomatis oleh fungsi suggest_id_columns. Fungsi analyze_and_recommend membaca "
        "tipe target, proporsi kelas terkecil, skewness, serta jumlah pasangan prediktor berkolerasi |r| > 0,80 untuk "
        "menetapkan jenis tugas dan saran model awal.",
    )
    add_body_para(
        doc,
        "Ketika pengguna menekan tombol optimasi di Tab 2, fungsi preprocess_dataset membagi data menjadi 80% partisi "
        "latih penuh (D_train_full) dan 20% partisi uji akhir (D_test) yang dikunci. Di dalam partisi latih penuh, "
        "program membuat pemisahan internal 80%/20% untuk mode Holdout cepat serta lipatan 3-Fold CV. Fungsi "
        "_fit_transform_features kemudian melatih OrdinalEncoder(unknown_value=-1), SimpleImputer(strategy='median'), "
        "dan StandardScaler hanya pada partisi latih sebelum menerapkannya ke partisi validasi dan uji. Setelah itu, "
        "sistem menjalankan skenario Baseline, GA murni, SA murni, dan AHGA-SA.",
    )
    add_body_para(
        doc,
        "Hasil subset dari Tab 2 diteruskan ke Tab 3 untuk penyetelan parameter model. Pengguna dapat menekan tombol "
        "Auto-Benchmark 4 Model guna membandingkan empat kandidat algoritma di atas subset terpilih, lalu menyetel "
        "parameter lewat mode manual atau GridSearchCV K-Fold. Program menyusun tabel ablasi tiga tahap yang "
        "membandingkan Baseline, hasil Lapis-1, dan hasil Lapis-2. Pada Tab 4, sistem menghitung kontribusi SHAP "
        "fitur terpilih, menyediakan formulir simulasi satu baris, memproses file CSV baru untuk prediksi massal, "
        "serta mengekspor bundel ahga_sa_pipeline.joblib beserta laporan Markdown.",
    )

    add_sub_heading(doc, "3.2 Rancangan Skenario")
    add_body_para(
        doc,
        "Pengujian sistem dijalankan di atas lima kumpulan data lintas domain yang merangkum kasus klasifikasi dan "
        "regresi non-linear. Empat dataset pertama merupakan data simulasi terkontrol untuk merepresentasikan skenario "
        "kesehatan IoMT, risiko kredit, reaktor manufaktur kimia (dengan suku sinus dan kuadratik), serta konsumsi "
        "energi bangunan (dengan suku kosinus dan nilai mutlak). Dataset kelima adalah data klinis nyata Wisconsin "
        "Breast Cancer Diagnostic berisi 569 observasi dan 30 fitur morfologi sel. Ringkasan kelima dataset beserta "
        "diagnosis otomatis Tab 1 tersaji pada Tabel 1.",
    )
    add_academic_table(
        doc,
        "Tabel 1. Rincian lima dataset uji dan hasil diagnosis otomatis Tab 1.",
        ["Dataset Studi Kasus", "n", "p", "Tugas", "Model & Fitness Rekomendasi", "Pasangan |r|>0,80 & Korelasi Puncak"],
        [
            ["1. Kesehatan / IoMT", "600", "22", "Klasifikasi", "XGBoost (F1-Macro)", "3 pasang; Body_Temp"],
            ["2. Keuangan / Risiko Kredit", "800", "20", "Klasifikasi", "XGBoost (Accuracy)", "4 pasang; Indikator_A"],
            ["3. Manufaktur Kimia", "500", "24", "Regresi", "SVR Kernel RBF (Neg-RMSE)", "0 pasang; Sensor_Cadangan_2"],
            ["4. Energi & Lingkungan Bangunan", "650", "18", "Regresi", "XGBoost (Neg-RMSE)", "0 pasang; Radiasi_Matahari_Wm2"],
            ["5. Diagnostik Medis Wisconsin", "569", "30", "Klasifikasi", "XGBoost (Accuracy)", "44 pasang; worst concave points"],
        ],
        col_widths_cm=[4.0, 1.0, 1.0, 2.0, 3.6, 3.6],
        font_pt=9.0,
    )
    add_body_para(
        doc,
        "Skenario pengujian terbagi menjadi tiga kelompok. Kelompok pertama membandingkan performa test set dari "
        "Baseline, GA murni, SA murni, dan AHGA-SA memakai parameter bawaan pada validasi 3-Fold CV. Kelompok kedua "
        "mengukur peningkatan performa setelah dilakukan tuning GridSearchCV 5-Fold dan auto-benchmark empat model di "
        "Tab 3. Kelompok ketiga menguji sensitivitas variasi parameter terhadap dataset Risiko Kredit dan Manufaktur "
        "Kimia dengan mengubah ukuran populasi, peluang mutasi, laju pendinginan, bobot parsimoni, dan mode validasi.",
    )

    add_sub_heading(doc, "3.3 Initial Solution (Solusi Awal)")
    add_body_para(
        doc,
        "Pembangkitan populasi awal yang sepenuhnya acak sering membuat populasi kecil (N = 4 sampai 6) tidak "
        "memiliki satu pun kandidat yang mencakup seluruh variabel kunci pada data berdimensi p >= 20. AHGA-SA "
        "mengatasi kelemahan tersebut lewat dua langkah pembentukan solusi awal di Tahap A. Sistem pertama-tama "
        "menghitung skor gabungan tiap fitur pada data latih memakai bobot 0,45 dari XGBoost, 0,35 dari Mutual "
        "Information, dan 0,20 dari nilai mutlak korelasi Pearson |r|. Pemakaian tiga ukuran sekaligus mencegah fitur "
        "non-linear tersingkir sebelum pencarian dimulai. Apabila p > 10 dan praseleksi aktif, fitur berperingkat "
        "terbawah dibuang hingga tersisa antara 60% dan 80% kandidat terbaik.",
    )
    add_body_para(
        doc,
        "Setelah kandidat tersaring menjadi k_pre fitur, sistem membentuk populasi awal P berukuran N dengan metode "
        "warm-start seeding. Tiga kromosom pertama langsung mengambil 35%, 55%, dan 75% fitur berperingkat teratas "
        "dari Tahap A. Sisa individu sebanyak N - 3 dibangkitkan secara acak tanpa duplikat dan dipastikan memiliki "
        "minimal satu bit bernilai 1. Pada metode pembanding GA murni dan SA murni, solusi awal tetap dibangkitkan "
        "acak sepenuhnya agar keunggulan dari Tahap A terlihat jelas saat dibandingkan.",
    )

    add_sub_heading(doc, "3.4 Stopping Criteria (Kriteria Penghentian)")
    add_body_para(
        doc,
        "Setiap algoritma metaheuristik dibatasi oleh anggaran iterasi yang sebanding agar waktu komputasi tetap "
        "nyaman untuk penggunaan interaktif. Pencarian pada GA murni berhenti setelah menyelesaikan G = max(3, 24 // N) "
        "generasi, yang bernilai 4 generasi pada N = 6. Pencarian pada SA murni berakhir sesudah mencapai batas "
        "iterasi maksimum sebanyak max(18, 4N), atau 24 langkah pengujian tetangga pada N = 6.",
    )
    add_body_para(
        doc,
        "Algoritma AHGA-SA berhenti setelah menuntaskan dua tahap evolusi (stage 1 dan stage 2), di mana setiap tahap "
        "menjalankan n_gen generasi (bawaan 2 generasi) lengkap dengan pemolesan tetangga SA sebanyak N evaluasi pada "
        "tiap generasi. Kelas FitnessEvaluator menyimpan hasil evaluasi setiap vektor biner ke dalam kamus memori "
        "berbasis byte (mask.tobytes()). Apabila kombinasi yang sama muncul lagi akibat elitisme atau mutasi berulang, "
        "sistem langsung mengambil nilai cache tanpa melatih ulang model, sehingga rata-rata 34 hingga 36 dari 138 "
        "panggilan evaluasi pada tiap eksperimen dapat dihemat.",
    )

    add_sub_heading(doc, "3.5 Analisis Parameter dan Fungsi Objektif")
    add_body_para(
        doc,
        "Pemilihan fungsi objektif harus mampu menjaga keseimbangan antara ketepatan prediksi dan penyusutan jumlah "
        "variabel. Jika penalti jumlah fitur terlalu besar, model akan kehilangan fitur penting; jika tidak ada "
        "penalti sama sekali, fitur pengganggu bisa ikut bertahan. Kelas FitnessEvaluator menggunakan fungsi objektif "
        "parsimoni skala-invarian sesuai Persamaan (2):",
    )
    add_formula_block(
        doc,
        "F_opt(x) = -RMSE(x)/RMSE_base - λ·(||x||_1 / p)  [Regresi];   M(x) - λ·(||x||_1 / p)  [Klasifikasi]",
        "2",
    )
    add_body_para(
        doc,
        "Pembagian terhadap RMSE_base (galat model ketika memakai seluruh fitur) pada Persamaan (2) membuat bobot "
        "parsimoni λ = 0,005 bekerja seragam pada target dengan rentang satuan berapa pun. Solusi baru x_baru akan "
        "menggantikan solusi terbaik x_best jika skornya melampaui F_opt(x_best) + 10^-7, atau apabila selisih "
        "skornya berada dalam toleransi 10^-7 namun jumlah fitur aktifnya lebih sedikit. Tekanan seleksi pada "
        "turnamen S_eff naik secara bertahap dari 2 menuju N seiring turunnya suhu T dengan faktor α = 0,90 dari "
        "suhu awal T_0 = 95. Tabel 2 merangkum seluruh parameter bawaan beserta perannya.",
    )
    add_academic_table(
        doc,
        "Tabel 2. Daftar parameter kontrol bawaan pada AHGA-SA Studio.",
        ["Parameter", "Simbol", "Nilai Bawaan", "Rentang di UI", "Fungsi Kontrol"],
        [
            ["Ukuran populasi", "N", "6", "4 – 16", "Mengatur keragaman kromosom dan durasi pencarian"],
            ["Generasi per tahap", "n_gen", "2", "1 – 4", "Mengatur panjang evolusi di Tahap 1 dan Tahap 2"],
            ["Peluang crossover", "Cr", "0,70", "0,40 – 0,95", "Mengatur frekuensi pertukaran segmen antar-induk"],
            ["Peluang mutasi", "Mr", "0,20", "0,05 – 0,50", "Mengatur peluang pembalikan bit untuk eksplorasi baru"],
            ["Suhu awal SA", "T_0", "95,0", "20,0 – 150,0", "Mengatur kelonggaran penerimaan langkah menurun di awal"],
            ["Laju pendinginan", "α", "0,90", "0,70 – 0,99", "Mengatur kecepatan penyusutan suhu dan kenaikan S_eff"],
            ["Bobot parsimoni", "λ", "0,005", "0,000 – 0,080", "Menekan jumlah fitur aktif tanpa mengorbankan akurasi"],
            ["Protokol validasi", "CV", "3-Fold CV", "3-CV / Holdout", "Menjaga stabilitas estimasi fitness di luar sampel latih"],
        ],
        col_widths_cm=[3.2, 1.5, 2.2, 2.6, 5.7],
        font_pt=9.0,
    )

    # =========================================================================
    # BAB IV: ANALISIS DAN PEMBAHASAN
    # =========================================================================
    add_chapter_heading(doc, "BAB IV ANALISIS DAN PEMBAHASAN")
    add_sub_heading(doc, "4.1 Penjelasan Implementasi Aplikasi")
    add_body_para(
        doc,
        "Dashboard AHGA-SA Studio menuntun pengguna melalui empat lencana status di bagian atas layar yang otomatis "
        "berubah menjadi hijau setiap kali satu tahap selesai dijalankan. Ketika pengguna berganti dataset atau "
        "mengubah kolom target di Tab 1, aplikasi langsung membersihkan hasil seleksi lama dan menyinkronkan ulang "
        "saran tugas serta model pada Tab 2 dan Tab 3. Mekanisme sinkronisasi ini mencegah terjadinya kesalahan "
        "ketika pengguna berpindah dari data klasifikasi ke data regresi dalam satu sesi yang sama.",
    )
    add_body_para(
        doc,
        "Visualisasi eksplorasi di Tab 1 memperlihatkan sebaran target dan hubungan variabel terkuatnya pada kelima "
        "dataset uji, sebagaimana tampak pada Gambar 1. Grafik histogram dengan ringkasan boxplot pada Manufaktur "
        "Kimia dan Energi Bangunan memperlihatkan sebaran target kontinu, sedangkan kurva kuadratik pada plot "
        "sebaran memperlihatkan sifat non-linear hubungan prediktor terhadap target. Pada Tab 2, setiap kartu metrik "
        "dilengkapi sparkline yang melacak lonjakan skor validasi serta penurunan jumlah fitur di setiap evaluasi. "
        "Pengguna kemudian berpindah ke Tab 3 untuk melihat bukti ablasi dua lapis dan mencoba tombol Auto-Benchmark "
        "4 Model sebelum melakukan simulasi atau ekspor model di Tab 4.",
    )
    add_figure(
        doc,
        ASSETS_DIR / "01_visualisasi_eda_5_dataset.png",
        "Gambar 1. Hasil eksplorasi Tab 1 pada lima dataset uji: distribusi target y (kiri) dan sebaran prediktor "
        "berkorelasi terkuat terhadap target (kanan).",
        max_width_cm=14.6,
    )

    add_sub_heading(doc, "4.2 Perbandingan Performa Metode Seleksi Fitur dan Optimasi Dua Lapis")
    add_body_para(
        doc,
        "Pengujian tahap pertama membandingkan performa test set dari Baseline (semua fitur), GA murni, SA murni, "
        "dan AHGA-SA pada validasi 3-Fold CV dengan seed acak 42. Tabel 3 merangkum seluruh metrik evaluasi akhir, "
        "sedangkan Gambar 2 menampilkan jejak konvergensi fitness dan pemangkasan fitur di sepanjang proses iterasi.",
    )

    fs_rows = []
    short_names = [
        "1. IoMT (F1%)",
        "2. Kredit (F1%)",
        "3. Kimia (RMSE)",
        "4. Energi (RMSE)",
        "5. Medis (F1%)",
    ]
    for sname, item in zip(short_names, summary):
        is_cls = item["task"] == "Klasifikasi"
        for idx_m, r in enumerate(item["fs_results"]):
            met_label = r["Metode"].split(". ", 1)[-1]
            main_val = f"{r['F1-Macro (%)']:.2f}" if is_cls else f"{r['RMSE']:.4f}"
            sec_val = f"{r['Accuracy (%)']:.2f}%" if is_cls else f"{r['R2-Score']:.4f}"
            third_val = f"{r['MCC']:.4f}" if is_cls else f"{r['AIC']:.2f}"
            fs_rows.append([
                sname if idx_m == 0 else "",
                met_label,
                str(r["Jumlah Fitur"]),
                f"{r['Reduksi (%)']:.1f}%",
                main_val,
                sec_val,
                third_val,
                f"{r['Train Time (ms)']:.1f}",
            ])

    add_academic_table(
        doc,
        "Tabel 3. Perbandingan performa seleksi fitur pada held-out test set (3-Fold CV, seed 42).",
        ["Dataset", "Metode", "Fitur", "Reduksi", "F1% / RMSE", "Acc% / R2", "MCC / AIC", "Latih (ms)"],
        fs_rows,
        col_widths_cm=[2.3, 2.8, 1.1, 1.4, 2.0, 1.9, 1.9, 1.8],
        font_pt=8.5,
    )

    add_figure(
        doc,
        ASSETS_DIR / "02_bukti_konvergensi_dan_performa_5_dataset.png",
        "Gambar 2. Kurva konvergensi validasi (kiri), penyusutan jumlah fitur aktif (tengah), dan perbandingan "
        "performa pada held-out test set (kanan).",
        max_width_cm=15.0,
    )

    add_body_para(
        doc,
        "Hasil pada Tabel 3 membuktikan perbaikan nyata pada kedua kasus regresi non-linear. Algoritma AHGA-SA pada "
        "Manufaktur Kimia memangkas 54,2% variabel (24 menjadi 11 fitur) dan langsung menurunkan RMSE menjadi 2,2784 "
        "dibandingkan Baseline (2,4155), GA murni (3,4853), maupun SA murni (2,5893). Pada Energi Bangunan, AHGA-SA "
        "membuang 61,1% variabel hingga tersisa 7 fitur sekaligus mencetak RMSE terendah yaitu 12,4310 (R² naik dari "
        "0,9375 ke 0,9443 dan AIC menyusut dari 706,22 menjadi 669,25). Penurunan curam pada kurva tengah Gambar 2 "
        "memperlihatkan momen ketika Tahap 2 mengunci kardinalitas subset di sekitar kandidat terbaik Tahap 1.",
    )
    add_body_para(
        doc,
        "Pada ketiga dataset klasifikasi dengan evaluator tetap XGBoost default, AHGA-SA konsisten menghasilkan "
        "subset fitur yang lebih ringkas atau lebih cepat dilatih daripada Baseline. Di dataset Kesehatan/IoMT, AHGA-SA "
        "menyisakan 10 dari 22 fitur (-54,5%), menaikkan AUC-ROC dari 92,75% ke 94,85%, dan memangkas waktu latih "
        "dari 141,4 ms menjadi 65,7 ms. Di dataset Risiko Kredit, AHGA-SA menyusutkan 60,0% fitur (20 menjadi 8) dan "
        "menaikkan F1-Macro sebesar 4,25 poin menjadi 80,29%. Meskipun SA murni sempat meraih skor F1-Macro sedikit "
        "lebih tinggi di IoMT (89,72% pada 13 fitur) dan Medis (97,16% pada 18 fitur), keunggulan lanjutan AHGA-SA "
        "justru tampak setelah model dituning dan diadu lintas algoritma di Tab 3.",
    )

    l2_rows = []
    for sname, item in zip(short_names, summary):
        is_cls = item["task"] == "Klasifikasi"
        base_r = item["fs_results"][0]
        tun_r = item["tuned_result"]
        win_r = item["benchmark_4_models"][0]
        base_m = f"{base_r['F1-Macro (%)']:.2f}%" if is_cls else f"{base_r['RMSE']:.4f}"
        tun_m = f"{tun_r['F1-Macro (%)']:.2f}%" if is_cls else f"{tun_r['RMSE']:.4f}"
        win_m = f"{win_r['F1-Macro (%)']:.2f}%" if is_cls else f"{win_r['RMSE']:.4f}"
        l2_rows.append([
            sname,
            str(tun_r["Jumlah Fitur"]),
            base_m,
            tun_m,
            win_r["Metode"],
            win_m,
            f"{win_r['Train Time (ms)']:.1f} ms",
        ])

    add_academic_table(
        doc,
        "Tabel 4. Evaluasi optimasi dua lapis (GridSearchCV) dan juara auto-benchmark 4 model di atas subset AHGA-SA.",
        ["Dataset", "Fitur", "Baseline", "L2 Tuned", "Juara Auto-Benchmark", "Skor Juara", "Waktu Latih"],
        l2_rows,
        col_widths_cm=[2.3, 1.1, 1.8, 1.8, 3.6, 2.3, 2.3],
        font_pt=8.8,
    )

    add_body_para(
        doc,
        "Data pada Tabel 4 memperlihatkan lonjakan performa setelah seleksi fitur dipadukan dengan penyetelan "
        "hyperparameter serta pembandingan empat model. Pada Manufaktur Kimia, penyetelan SVR kernel RBF lewat "
        "GridSearchCV (C = 25,0; gamma = 0,01; epsilon = 0,1) di atas 11 fitur terpilih menurunkan RMSE hingga "
        "0,8762—atau berkurang 63,7% dari Baseline (2,4155)—disertai kenaikan R² menjadi 0,9889 dan penurunan AIC "
        "ke -4,44. Pada Energi Bangunan, penyetelan XGBoost menurunkan RMSE menjadi 11,1570 (R² = 0,9551), bahkan "
        "algoritma Ridge Regression di dalam auto-benchmark Tab 3 mencapai RMSE 5,8718 (R² = 0,9876) hanya dengan "
        "7 fitur terpilih.",
    )
    add_body_para(
        doc,
        "Keuntungan fitur Auto-Benchmark 4 Model juga terlihat jelas pada data klasifikasi setelah fitur pengganggu "
        "dibuang oleh AHGA-SA. Di dataset Risiko Kredit (8 fitur), model SVC kernel RBF melampaui XGBoost dan meraih "
        "F1-Macro 86,94% (Accuracy 90,62%, AUC-ROC 94,47%) dalam 37,6 ms, atau unggul 10,90 poin di atas Baseline "
        "20-fitur. Di dataset Kesehatan/IoMT (10 fitur), Random Forest Classifier mencetak F1-Macro 87,70% mengalahkan "
        "Baseline (86,29%). Pada data klinis Wisconsin (15 fitur), SVC kernel RBF melampaui Baseline 30-fitur "
        "(F1-Macro 97,19% vs. 97,16%; MCC 0,9439 vs. 0,9433) hanya dalam 12,3 ms, atau 7,7 kali lebih cepat daripada "
        "Baseline (94,7 ms). Kesesuaian garis prediksi, kurva ROC, dan peringkat kontribusi SHAP tertera pada Gambar 3 "
        "dan Gambar 4.",
    )

    add_figure(
        doc,
        ASSETS_DIR / "03_diagnostik_prediksi_tuned_5_dataset.png",
        "Gambar 3. Diagnostik hasil prediksi Lapis-2 pada held-out test set: confusion matrix dan kurva ROC "
        "(klasifikasi) serta grafik garis aktual vs. prediksi dan scatter ideal y = x (regresi).",
        max_width_cm=14.6,
    )
    add_figure(
        doc,
        ASSETS_DIR / "04_kontribusi_fitur_terpilih_5_dataset.png",
        "Gambar 4. Peringkat kontribusi relatif SHAP (%) fitur terpilih AHGA-SA pada lima dataset.",
        max_width_cm=14.0,
    )

    add_sub_heading(doc, "4.3 Pengaruh Variasi Parameter")
    add_body_para(
        doc,
        "Analisis sensitivitas dilakukan dengan mengubah satu parameter pada satu percobaan di luar setelan bawaan "
        "(N = 6, Mr = 0,20, alpha = 0,90, lambda = 0,005, 3-Fold CV) pada dataset Risiko Kredit dan Manufaktur Kimia. "
        "Tabel 5 serta Gambar 5 menyajikan hasil pengukuran perubahan dimensi, skor uji, dan waktu seleksi.",
    )

    sens_rows = []
    for k_row, r_row in zip(sens["Klasifikasi"], sens["Regresi"]):
        sens_rows.append([
            k_row["Skenario"],
            f"{k_row['Jumlah Fitur']} (-{k_row['Reduksi (%)']:.0f}%)",
            f"{k_row['Metrik Utama']:.2f}%",
            f"{k_row['FS Time (ms)']:.0f}",
            f"{r_row['Jumlah Fitur']} (-{r_row['Reduksi (%)']:.0f}%)",
            f"{r_row['Metrik Utama']:.4f}",
            f"{r_row['FS Time (ms)']:.0f}",
        ])

    add_academic_table(
        doc,
        "Tabel 5. Pengaruh variasi parameter AHGA-SA terhadap Risiko Kredit (Klasifikasi) dan Manufaktur Kimia (Regresi).",
        [
            "Skenario Variasi",
            "Fitur (Kls)",
            "F1-Macro",
            "Waktu (ms)",
            "Fitur (Reg)",
            "RMSE",
            "Waktu (ms)",
        ],
        sens_rows,
        col_widths_cm=[4.3, 1.9, 1.7, 1.6, 1.9, 1.9, 1.9],
        font_pt=8.5,
    )

    add_figure(
        doc,
        ASSETS_DIR / "05_sensitivitas_parameter.png",
        "Gambar 5. Dampak variasi parameter kontrol AHGA-SA terhadap F1-Macro Risiko Kredit (kiri) dan RMSE "
        "Manufaktur Kimia (kanan).",
        max_width_cm=14.8,
    )

    add_body_para(
        doc,
        "Perbandingan protokol validasi pada Tabel 5 memperlihatkan pertukaran langsung antara kecepatan dan daya "
        "generalisasi. Mode Holdout 16% selesai 2,2 hingga 3,1 kali lebih cepat dibanding 3-Fold CV (1.618 ms di "
        "Kredit dan 693 ms di Kimia), tetapi menghasilkan skor uji lebih buruk di kedua kasus: F1-Macro Kredit turun "
        "dari 80,29% menjadi 79,29%, sedangkan RMSE Kimia memburuk dari 2,2784 menjadi 2,3452 dengan 15 fitur. "
        "Pemakaian 3-Fold CV terbukti mencegah pencarian subset terjebak oleh fluktuasi satu potongan validasi kecil.",
    )
    add_body_para(
        doc,
        "Variasi ukuran populasi N memengaruhi keluasan eksplorasi dan durasi eksekusi secara linier. Menaikkan N "
        "dari 4 ke 10 pada Risiko Kredit memperkaya kombinasi kandidat sehingga F1-Macro naik dari 80,99% (12 fitur) "
        "menjadi 85,20% (8 fitur), namun waktu seleksi membengkak dari 3.277 ms menjadi 8.143 ms. Sebaliknya, pada "
        "Manufaktur Kimia, warm-start seeding membuat N = 4, 6, dan 10 seluruhnya menemukan subset 11 fitur dengan "
        "RMSE identik 2,2784, sehingga N = 6 memberi kompromi terbaik untuk penggunaan dashboard interaktif.",
    )
    add_body_para(
        doc,
        "Pengaturan peluang mutasi Mr, laju pendinginan alpha, dan bobot parsimoni lambda perlu disesuaikan dengan "
        "karakter data. Pada Risiko Kredit yang mengandung banyak variabel redundan, mutasi tinggi (Mr = 0,40) "
        "menemukan subset 5 fitur (-75,0%) dengan F1-Macro 87,20%, sementara parsimoni agresif (lambda = 0,030) "
        "merampingkan fitur menjadi 7 dengan F1-Macro 85,20%. Sebaliknya, pada Manufaktur Kimia yang peka terhadap "
        "kehilangan suku pembentuk kurva non-linear, mutasi rendah (Mr = 0,05) menghasilkan RMSE lebih baik (2,1944 "
        "pada 10 fitur), dan pendinginan cepat (alpha = 0,75) mempercepat penguncian turnamen hingga mencetak RMSE "
        "2,1721 pada 9 fitur.",
    )

    # =========================================================================
    # BAB V: KESIMPULAN
    # =========================================================================
    add_chapter_heading(doc, "BAB V KESIMPULAN DAN SARAN")
    add_sub_heading(doc, "5.1 Kesimpulan")
    add_body_para(
        doc,
        "Aplikasi AHGA-SA Studio menyatukan diagnosis struktur data, seleksi fitur metaheuristik, auto-benchmark, "
        "penyetelan hyperparameter dua lapis, serta interpretabilitas SHAP dalam arsitektur bebas kebocoran data. "
        "Pembaruan algoritma melalui 3-Fold CV termemoisasi, praseleksi gabungan tiga metrik, warm-start seeding, "
        "elitisme, dan penalti parsimoni skala-invarian berhasil mengatasi penurunan performa pada pemodelan regresi "
        "non-linear.",
    )
    add_body_para(
        doc,
        "Hasil uji pada lima dataset lintas bidang mencatat reduksi dimensi sebesar 50,0% hingga 61,1%. Pada regresi "
        "Manufaktur Kimia, optimasi dua lapis menurunkan galat RMSE sebesar 63,7% dari 2,4155 menjadi 0,8762 dengan "
        "R² mencapai 0,9889, sedangkan pada Energi Bangunan RMSE turun dari 13,1676 menjadi 11,1570 (R² = 0,9551). "
        "Fitur Auto-Benchmark pada subset terpilih AHGA-SA juga membuktikan keunggulan model SVC kernel RBF yang "
        "menaikkan F1-Macro Risiko Kredit menjadi 86,94% serta mempercepat pelatihan data medis Wisconsin hingga "
        "7,7 kali lipat pada F1-Macro 97,19%.",
    )

    add_sub_heading(doc, "5.2 Saran")
    add_body_para(
        doc,
        "Pengembangan berikutnya dapat diarahkan pada optimasi multi-objektif berbasis Pareto front agar pengguna "
        "dapat memilih kompromi antara akurasi dan jumlah fitur dari satu kali proses pencarian. Pengujian statistik "
        "menggunakan nested cross-validation lintas beberapa seed acak dan uji non-parametrik Wilcoxon juga disarankan "
        "untuk memperkaya validasi pada dataset nyata berdimensi lebih besar.",
    )

    # =========================================================================
    # DAFTAR PUSTAKA
    # =========================================================================
    add_chapter_heading(doc, "DAFTAR PUSTAKA")
    refs = [
        "Aarts, E., & Korst, J. (1989). Simulated Annealing and Boltzmann Machines. New York: John Wiley & Sons.",
        "Alzughaibi, S. A., Ahmad, I., & Alassafi, M. (2026). AHGA-SA: A novel adaptive hybrid framework for feature selection in IoT-oriented intrusion detection with explainable AI. Sensors, 26(13), 4247.",
        "Battiti, R. (1994). Using mutual information for selecting features in supervised neural net learning. IEEE Transactions on Neural Networks, 5(4), 537–550.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "Chandrashekar, G., & Sahin, F. (2014). A survey on feature selection methods. Computers & Electrical Engineering, 40(1), 16–28.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.",
        "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",
        "Dash, M., & Liu, H. (1997). Feature selection for classification. Intelligent Data Analysis, 1(1–4), 131–156.",
        "Drucker, H., Burges, C. J. C., Kaufman, L., Smola, A., & Vapnik, V. (1997). Support vector regression machines. Advances in Neural Information Processing Systems, 9, 155–161.",
        "Goldberg, D. E. (1989). Genetic Algorithms in Search, Optimization, and Machine Learning. Reading, MA: Addison-Wesley.",
        "Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature selection. Journal of Machine Learning Research, 3, 1157–1182.",
        "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. Technometrics, 12(1), 55–67.",
        "Holland, J. H. (1992). Adaptation in Natural and Artificial Systems. Cambridge, MA: MIT Press.",
        "Kabir, M. M., Shahjahan, M., & Murase, K. (2011). A new local search based hybrid genetic algorithm for feature selection. Neurocomputing, 74(17), 2914–2928.",
        "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 1–21.",
        "Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. Science, 220(4598), 671–680.",
        "Kohavi, R., & John, G. H. (1997). Wrappers for feature subset selection. Artificial Intelligence, 97(1–2), 273–324.",
        "Liu, H., & Yu, L. (2005). Toward integrating feature selection algorithms for classification and clustering. IEEE Transactions on Knowledge and Data Engineering, 17(4), 491–502.",
        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30, 4765–4774.",
        "Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of state calculations by fast computing machines. Journal of Chemical Physics, 21(6), 1087–1092.",
        "Oh, I.-S., Lee, J.-S., & Moon, B.-R. (2004). Hybrid genetic algorithms for feature selection. IEEE Transactions on Pattern Analysis and Machine Intelligence, 26(11), 1424–1437.",
        "Peng, H., Long, F., & Ding, C. (2005). Feature selection based on mutual information: Criteria of max-dependency, max-relevance, and min-redundancy. IEEE Transactions on Pattern Analysis and Machine Intelligence, 27(8), 1226–1238.",
        "Raidl, G. R. (2006). A unified view on hybrid metaheuristics. Proceedings of the International Workshop on Hybrid Metaheuristics, 1–12.",
        "Saeys, Y., Inza, I., & Larrañaga, P. (2007). A review of feature selection techniques in bioinformatics. Bioinformatics, 23(19), 2507–2517.",
        "Shapley, L. S. (1953). A value for n-person games. Contributions to the Theory of Games, Vol. II, 307–317.",
        "Siedlecki, W., & Sklansky, J. (1989). A note on genetic algorithms for large-scale feature selection. Pattern Recognition Letters, 10(5), 335–347.",
        "Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. Statistics and Computing, 14(3), 199–222.",
        "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society: Series B, 58(1), 267–288.",
        "Xue, B., Zhang, M., Browne, W. N., & Yao, X. (2016). A survey on evolutionary computation approaches to feature selection. IEEE Transactions on Evolutionary Computation, 20(4), 606–626.",
        "Yang, J., & Honavar, V. (1998). Feature subset selection using a genetic algorithm. IEEE Intelligent Systems and Their Applications, 13(2), 44–49.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(3)
        rr = p.add_run(rf)
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(11)
        rr.font.color.rgb = BLACK

    # =========================================================================
    # LAMPIRAN: PANDUAN AKSES & PANDUAN PENGGUNAAN
    # =========================================================================
    add_chapter_heading(doc, "LAMPIRAN PANDUAN AKSES DAN PENGGUNAAN APLIKASI")

    add_sub_heading(doc, "Lampiran A. Panduan Akses, Struktur Proyek, dan Instalasi")
    add_body_para(
        doc,
        "Aplikasi AHGA-SA Studio berjalan di atas Python 3.13 dan Streamlit 1.67.0 dalam direktori kerja "
        "ahga-sa-studio. Direktori tersebut memuat streamlit_app.py (antarmuka empat tab), ahga_engine.py (modul "
        "komputasi), .streamlit/config.toml (pengaturan tema terang dan gelap), requirements.txt (daftar pustaka), "
        "dan tests/test_ahga_studio.py (pengujian unit). Pengguna menjalankan perintah berikut melalui Windows "
        "PowerShell untuk mengaktifkan aplikasi di komputer lokal:",
        indent=False,
    )
    add_code_block(
        doc,
        [
            'cd "C:\\Users\\Ayuning Maretania Q\\.gemini\\antigravity\\scratch\\ahga-sa-studio"',
            "python -m venv .venv",
            ".\\.venv\\Scripts\\Activate.ps1",
            "pip install -r requirements.txt",
            "streamlit run streamlit_app.py --server.port 8501",
        ],
    )
    add_body_para(
        doc,
        "Server lokal membuka alamat http://localhost:8501 atau http://127.0.0.1:8501 pada peramban. Pengguna dapat "
        "mengganti tampilan terang dan gelap melalui menu pojok kanan atas Settings lalu memilih Theme. Untuk akses "
        "daring, proyek ini dapat diunggah ke repositori GitHub dan dihubungkan ke layanan Streamlit Community Cloud "
        "(https://share.streamlit.io) dengan berkas utama streamlit_app.py.",
        indent=True,
    )

    add_sub_heading(doc, "Lampiran B. Panduan Penggunaan (User Manual)")
    add_sub_sub_heading(doc, "1. Tab 1 — Eksplorasi & Diagnosis")
    add_body_para(
        doc,
        "Pengguna memilih sumber data pada panel atas ('Dataset bawaan' atau 'Unggah CSV'), menentukan kolom target "
        "(y), dan memeriksa kotak 'Buang kolom ID / leakage'. Empat kartu KPI langsung menampilkan jumlah baris, "
        "jumlah prediktor, kelengkapan data, dan jumlah pasangan multikolinearitas. Grafik di bawahnya menampilkan "
        "distribusi target, hubungan prediktor terhadap target, heatmap korelasi, serta rekomendasi tugas dan model.",
    )

    add_sub_sub_heading(doc, "2. Tab 2 — Seleksi Fitur (AHGA-SA)")
    add_body_para(
        doc,
        "Panel Tab 2 mewarisi saran tugas, evaluator, dan metrik fitness dari Tab 1. Pengguna memilih protokol "
        "validasi ('3-Fold CV' atau 'Holdout 16%'), bobot parsimoni (lambda), serta parameter N, Cr, Mr, T0, dan "
        "alpha, lalu menekan tombol 'Jalankan optimasi seleksi fitur (GA, SA, AHGA-SA)'. Sistem menampilkan kurva "
        "konvergensi, dinamika jumlah fitur, peta biner fitur terpilih, dan tombol unduhan ringkasan CSV.",
    )

    add_sub_sub_heading(doc, "3. Tab 3 — Benchmark & Tuning Model")
    add_body_para(
        doc,
        "Pengguna memilih subset fitur aktif serta salah satu algoritma prediktif. Tombol 'Auto-benchmark 4 model' "
        "langsung membandingkan empat kandidat model sekaligus pada subset tersebut. Tombol 'Latih & evaluasi model "
        "terpilih' menjalankan penyetelan manual atau GridSearchCV K-Fold, lalu menampilkan tabel ablasi tiga tahap, "
        "grafik garis aktual vs. prediksi atau kurva ROC, dan log peringkat cross-validation.",
    )

    add_sub_sub_heading(doc, "4. Tab 4 — Interpretabilitas, Simulasi & Ekspor")
    add_body_para(
        doc,
        "Formulir simulasi di bagian atas Tab 4 menerima nilai numerik maupun kategori asli untuk memprediksi satu "
        "sampel baru secara instan. Panel di bawahnya menyediakan unggahan CSV baru untuk prediksi massal serta "
        "tombol unduh pipeline (ahga_sa_pipeline.joblib) dan laporan optimasi (.md). Sisi kanan menampilkan grafik "
        "peringkat kontribusi SHAP dan sebaran dampak nilai fitur. Kode berikut menunjukkan cara memuat ulang file "
        "pipeline .joblib di skrip Python terpisah:",
    )
    add_code_block(
        doc,
        [
            "import joblib, pandas as pd",
            'bundle = joblib.load("ahga_sa_pipeline.joblib")',
            'df_baru = pd.read_csv("sampel_baru.csv")',
            'X_work = df_baru[bundle["feature_names"]].copy()',
            'if bundle["cat_cols"] and bundle["cat_enc_full"] is not None:',
            '    X_work[bundle["cat_cols"]] = bundle["cat_enc_full"].transform(X_work[bundle["cat_cols"]].astype(str))',
            'X_scaled = bundle["scl_full"].transform(bundle["imp_full"].transform(X_work.values))',
            'prediksi = bundle["model"].predict(X_scaled[:, bundle["selected_indices"]])',
        ],
    )

    add_sub_heading(doc, "Lampiran C. Source Code (Coding) dan Tautan Repositori")
    add_body_para(
        doc,
        "Seluruh berkas kode program AHGA-SA Studio tersusun secara modular, disertai komentar penjelasan pada "
        "setiap tahapan logika, dan siap dijalankan langsung menggunakan perintah streamlit run streamlit_app.py. "
        "Apabila proyek diunggah ke layanan kontrol versi daring, tautan repositori dapat dicantumkan pada baris "
        "berikut: Tautan Repositori GitHub: [https://github.com/<username>/ahga-sa-studio — sesuaikan dengan URL "
        "repositori Anda]. Daftar kode lengkap untuk keempat berkas utama aplikasi disajikan di bawah ini.",
        indent=False,
    )
    add_full_source_listing(doc, "1. Daftar Pustaka Dependensi (requirements.txt)", PROJECT_DIR / "requirements.txt")
    add_full_source_listing(doc, "2. Konfigurasi Tema Aplikasi (.streamlit/config.toml)", PROJECT_DIR / ".streamlit" / "config.toml")
    add_full_source_listing(doc, "3. Modul Mesin Komputasi & Metaheuristik (ahga_engine.py)", PROJECT_DIR / "ahga_engine.py")
    add_full_source_listing(doc, "4. Aplikasi Antarmuka Dashboard (streamlit_app.py)", PROJECT_DIR / "streamlit_app.py")

    try:
        doc.save(str(OUT_DOCX))
        print("Saved revised Word report:", OUT_DOCX)
    except PermissionError:
        alt_out = PROJECT_DIR / "Laporan_AHGA_SA_Studio_Lengkap.docx"
        doc.save(str(alt_out))
        print("Original file locked (open in Word); saved to:", alt_out)


if __name__ == "__main__":
    build_report()
