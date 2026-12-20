"""
深圳大学《人工智能导论》课程论文一键排版导出脚本（Word .docx + PDF）。

严格遵循《人工智能导论》期末考试格式规范：
- 正文：宋体小四号（12 pt），西文 Times New Roman，1.5 倍行距，首行缩进 2 字符
- 一级标题：黑体四号（14 pt）加粗；二级标题：黑体小四号（12 pt）加粗
- 封面页：独立成页，含 8 项必备字段（课程名称、论文题目、学生姓名、学号、专业、班级、指导教师、提交日期）
- 图表：嵌入 figures/evidence/*.png 300 dpi 高清图；表格采用标准学术三线表
- 数学与引文：正文引文自动上标，公式与符号规范排版，无裸 LaTeX 残留
- 参考文献：GB/T 7714 五号宋体悬挂缩进
- 附录：含 A.生成式AI工具使用声明、B.九被试明细表、C.核心代码片段与环境说明
"""

import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DRAFT_MD = PROJECT_ROOT / "docs" / "paper_draft_v1.md"
OUT_DOCX = PROJECT_ROOT / "docs" / "学号-姓名-人工智能导论课程论文_初稿.docx"
OUT_PDF = PROJECT_ROOT / "docs" / "学号-姓名-人工智能导论课程论文_初稿.pdf"


def set_run_font(run, cn_font="宋体", en_font="Times New Roman", size_pt=12, bold=False, italic=False, color=None):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:cs"), en_font)


def add_page_number_field(paragraph):
    run1 = paragraph.add_run("- ")
    set_run_font(run1, "宋体", "Times New Roman", 10)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run_f = paragraph.add_run()
    set_run_font(run_f, "宋体", "Times New Roman", 10)
    run_f._r.append(fldChar1)
    run_f._r.append(instrText)
    run_f._r.append(fldChar2)
    run_f._r.append(fldChar3)
    run2 = paragraph.add_run(" -")
    set_run_font(run2, "宋体", "Times New Roman", 10)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is not None:
            tcBorders.remove(el)
        el = OxmlElement(f"w:{edge}")
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_formatted_runs(p, text, cn_font="宋体", en_font="Times New Roman", size_pt=12, base_bold=False, allow_cite_sup=True):
    """
    解析行内 **粗体**、$数学表达式$、`代码` 和 [n]/[n-m] 上标引文，规范渲染到 Word 段落中。
    """
    # 先拆分 **bold**
    tokens = re.split(r"(\*\*.*?\*\*)", text)
    for tok in tokens:
        if not tok:
            continue
        is_bold = base_bold
        content = tok
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            is_bold = True
            content = tok[2:-2]

        # 再拆分 $math$ 和 `code`
        sub_tokens = re.split(r"(\$[^$]+\$|`[^`]+`)", content)
        for st in sub_tokens:
            if not st:
                continue
            if st.startswith("$") and st.endswith("$"):
                render_inline_math(p, st[1:-1], cn_font, en_font, size_pt, is_bold)
            elif st.startswith("`") and st.endswith("`"):
                r = p.add_run(st[1:-1])
                set_run_font(r, cn_font, "Consolas", size_pt - 1, bold=is_bold)
            else:
                if allow_cite_sup:
                    cite_parts = re.split(r"(\[\d+(?:-\d+)?\])", st)
                    for cp in cite_parts:
                        if not cp:
                            continue
                        if re.fullmatch(r"\[\d+(?:-\d+)?\]", cp):
                            r = p.add_run(cp)
                            set_run_font(r, cn_font, en_font, size_pt, bold=is_bold)
                            r.font.superscript = True
                        else:
                            r = p.add_run(cp)
                            set_run_font(r, cn_font, en_font, size_pt, bold=is_bold)
                else:
                    r = p.add_run(st)
                    set_run_font(r, cn_font, en_font, size_pt, bold=is_bold)


def render_inline_math(p, expr, cn_font="宋体", en_font="Times New Roman", size_pt=12, bold=False):
    """将常见行内 LaTeX 数学表达转换为干净的 Word 符号与下标/上标排版。"""
    s = expr.strip()
    replacements = [
        (r"\Delta_{\text{leak}}", "Δ_SUB{leak}"),
        (r"\Delta_{\text{split}}", "Δ_SUB{split}"),
        (r"\text{Acc}_{\text{val}}", "Acc_SUB{val}"),
        (r"\text{Acc}_{\text{best-E}}", "Acc_SUB{best-E}"),
        (r"\text{Acc}_{\text{last}}", "Acc_SUB{last}"),
        (r"\text{Acc}_{\text{C2}}", "Acc_SUB{C2}"),
        (r"\text{Acc}_{\text{C1}}", "Acc_SUB{C1}"),
        (r"L_{\text{val}}", "L_SUB{val}"),
        (r"\beta_1", "β_SUB{1}"),
        (r"\beta_2", "β_SUB{2}"),
        (r"p_{\text{adj}}", "p_SUB{adj}"),
        (r"F_1", "F_SUB{1}"),
        (r"F_2", "F_SUB{2}"),
        (r"2\times 10^{-4}", "2×10_SUP{-4}"),
        (r"\times 10^6", "×10_SUP{6}"),
        (r"\to", "→"),
        (r"\times", "×"),
        (r"\in", "∈"),
        (r"\mu", "μ"),
        (r"\beta", "β"),
        (r"\theta", "θ"),
        (r"\gamma", "γ"),
        (r"\alpha", "α"),
        (r"\pm", "±"),
        (r"\text{ s}", " s"),
        (r"\text{ Hz}", " Hz"),
        (r"\text{ dB}", " dB"),
        (r"\text{–}", "–"),
        (r"\%", "%"),
        (r"–", "–"),
        (r"\rightarrow", "→"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # 清理残留 \text{...}
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # 负号美化
    s = re.sub(r"(?<!\w)-(\d)", r"−\1", s)

    parts = re.split(r"(_SUB\{[^}]+\}|_SUP\{[^}]+\})", s)
    for part in parts:
        if not part:
            continue
        if part.startswith("_SUB{") and part.endswith("}"):
            r = p.add_run(part[5:-1])
            set_run_font(r, cn_font, en_font, size_pt, bold=bold, italic=False)
            r.font.subscript = True
        elif part.startswith("_SUP{") and part.endswith("}"):
            r = p.add_run(part[5:-1])
            set_run_font(r, cn_font, en_font, size_pt, bold=bold, italic=False)
            r.font.superscript = True
        else:
            # 单字母统计变量斜体（p, W, n, t, L），其余正常
            sub_vars = re.split(r"(\b[pWntL]\b)", part)
            for sv in sub_vars:
                if not sv:
                    continue
                is_var = bool(re.fullmatch(r"[pWntL]", sv))
                r = p.add_run(sv)
                set_run_font(r, cn_font, en_font, size_pt, bold=bold, italic=is_var)


def add_display_equation(doc, expr, eq_num):
    """使用无边框两列表格实现公式居中、编号右对齐。"""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    widths = [Cm(13.8), Cm(1.6)]
    for i, w in enumerate(widths):
        cell = tbl.cell(0, i)
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(cell)
        set_cell_margins(cell, top=40, bottom=40, left=20, right=20)

    p_eq = tbl.cell(0, 0).paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(4)
    p_eq.paragraph_format.space_after = Pt(4)
    p_eq.paragraph_format.line_spacing = 1.2
    render_inline_math(p_eq, expr, "宋体", "Times New Roman", 12, bold=False)

    p_num = tbl.cell(0, 1).paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(4)
    p_num.paragraph_format.space_after = Pt(4)
    r = p_num.add_run(f"({eq_num})")
    set_run_font(r, "宋体", "Times New Roman", 12)


def add_academic_table(doc, headers, rows, font_size=9.5):
    """添加标准三线表（顶线 1.5pt、表头底线 0.75pt、底线 1.5pt，无竖线）。"""
    n_cols = len(headers)
    tbl = doc.add_table(rows=len(rows) + 1, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True

    # 表头
    hdr_cells = tbl.rows[0].cells
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h_text in enumerate(headers):
        cell = hdr_cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "F2F4F8")
        set_cell_borders(
            cell,
            top=("single", 12, "000000"),     # 1.5 pt
            bottom=("single", 6, "000000"),   # 0.75 pt
        )
        set_cell_margins(cell, top=70, bottom=70, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        add_formatted_runs(p, h_text.strip(), "宋体", "Times New Roman", font_size, base_bold=True, allow_cite_sup=False)

    # 数据行
    for i, row_vals in enumerate(rows):
        is_last = i == len(rows) - 1
        row_cells = tbl.rows[i + 1].cells
        # 禁止跨页拆行
        trPr_r = tbl.rows[i + 1]._tr.get_or_add_trPr()
        trPr_r.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, val in enumerate(row_vals):
            cell = row_cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_borders(
                cell,
                bottom=("single", 12, "000000") if is_last else None,
            )
            set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, val.strip(), "宋体", "Times New Roman", font_size, base_bold=False, allow_cite_sup=False)

    # 表后空小段
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)
    p_sp.paragraph_format.line_spacing = 1.0


def build_cover_page(doc, cover_items):
    """构建深圳大学规范封面页（含 8 项必备字段）。"""
    for _ in range(2):
        p_blank = doc.add_paragraph()
        p_blank.paragraph_format.line_spacing = 1.5

    p_univ = doc.add_paragraph()
    p_univ.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_univ.paragraph_format.space_after = Pt(18)
    r = p_univ.add_run("深圳大学《人工智能导论》课程论文")
    set_run_font(r, "黑体", "Times New Roman", 18, bold=True)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(36)
    p_title.paragraph_format.line_spacing = 1.4
    r_t = p_title.add_run("运动想象脑电解码中的模型评估偏差：\nEEG Conformer 的复现与实证分析")
    set_run_font(r_t, "黑体", "Times New Roman", 20, bold=True)

    # 8 项信息表（经典下划线风格）
    tbl = doc.add_table(rows=len(cover_items), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    col_w = [Cm(3.6), Cm(9.8)]
    for idx, (k, v) in enumerate(cover_items):
        c0, c1 = tbl.rows[idx].cells
        c0.width, c1.width = col_w[0], col_w[1]
        c0.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        c1.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        set_cell_borders(c0)
        set_cell_borders(c1, bottom=("single", 6, "000000"))
        set_cell_margins(c0, top=120, bottom=80, left=60, right=60)
        set_cell_margins(c1, top=120, bottom=80, left=80, right=60)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(f"{k}：")
        set_run_font(r0, "黑体", "Times New Roman", 14, bold=False)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(v)
        color = (180, 30, 30) if "待填写" in v else None
        set_run_font(r1, "宋体", "Times New Roman", 13, bold=False, color=color)

    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note.paragraph_format.space_before = Pt(36)
    r_n = p_note.add_run("（注：纸质版提交时请将“深圳大学考试答题纸”置于首页并自行装订，提交前请填实标红待填项并删除本提示）")
    set_run_font(r_n, "宋体", "Times New Roman", 9.5, color=(120, 120, 120))

    doc.add_page_break()


def parse_markdown_table(lines, start_idx):
    headers = [c.strip() for c in lines[start_idx].strip().strip("|").split("|")]
    idx = start_idx + 2  # 跳过对齐行
    rows = []
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        row = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
        rows.append(row)
        idx += 1
    return headers, rows, idx


def main():
    text = DRAFT_MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()

    # 页面设置
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)
    section.different_first_page_header_footer = True

    # 页眉（正文页）
    header = section.header
    p_hdr = header.paragraphs[0]
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_hdr = p_hdr.add_run("深圳大学《人工智能导论》课程论文")
    set_run_font(r_hdr, "宋体", "Times New Roman", 9, color=(100, 100, 100))

    # 页脚页码（正文页）
    footer = section.footer
    p_ftr = footer.paragraphs[0]
    p_ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(p_ftr)

    # 默认 Normal 样式
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.paragraph_format.line_spacing = 1.5

    # 解析封面 8 项
    cover_items = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "---":
            i += 1
            break
        if lines[i].strip().startswith("|") and not lines[i].strip().startswith("|---") and "项目" not in lines[i]:
            parts = [c.strip().replace("**", "") for c in lines[i].strip().strip("|").split("|")]
            if len(parts) >= 2:
                cover_items.append((parts[0], parts[1]))
        i += 1

    build_cover_page(doc, cover_items)

    # 状态标志
    in_references = False
    in_code_block = False
    code_lines = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 代码块处理
        if stripped.startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_lines = []
            else:
                in_code_block = False
                # 将代码块放入浅灰底框单格表格中
                tbl = doc.add_table(rows=1, cols=1)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                cell = tbl.cell(0, 0)
                set_cell_shading(cell, "F6F8FA")
                set_cell_borders(
                    cell,
                    top=("single", 4, "D0D7DE"),
                    bottom=("single", 4, "D0D7DE"),
                    left=("single", 4, "D0D7DE"),
                    right=("single", 4, "D0D7DE"),
                )
                set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
                p_code = cell.paragraphs[0]
                p_code.paragraph_format.line_spacing = 1.15
                p_code.paragraph_format.space_before = Pt(0)
                p_code.paragraph_format.space_after = Pt(0)
                r_c = p_code.add_run("\n".join(code_lines))
                set_run_font(r_c, "宋体", "Consolas", 8.5, color=(30, 30, 30))
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_after = Pt(4)
            i += 1
            continue

        if in_code_block:
            code_lines.append(line)
            i += 1
            continue

        if not stripped or stripped == "---":
            i += 1
            continue

        # 论文主标题 (# ...)
        if stripped.startswith("# ") and not stripped.startswith("##"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(14)
            p.paragraph_format.line_spacing = 1.35
            r = p.add_run(stripped[2:].strip())
            set_run_font(r, "黑体", "Times New Roman", 16, bold=True)
            i += 1
            continue

        # 一级标题 (## ...)
        if stripped.startswith("## ") and not stripped.startswith("###"):
            title_text = stripped[3:].strip()
            if title_text == "参考文献":
                in_references = True
            elif title_text == "附录":
                in_references = False
                doc.add_page_break()
            else:
                in_references = False

            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            r = p.add_run(title_text)
            set_run_font(r, "黑体", "Times New Roman", 14, bold=True)
            i += 1
            continue

        # 二级标题 (### ...)
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.keep_with_next = True
            r = p.add_run(stripped[4:].strip())
            set_run_font(r, "黑体", "Times New Roman", 12, bold=True)
            i += 1
            continue

        # 独立公式 ($$ ... \tag{n} $$)
        if stripped.startswith("$$") and stripped.endswith("$$"):
            inner = stripped[2:-2].strip()
            m_tag = re.search(r"\\tag\{(\d+)\}", inner)
            eq_num = m_tag.group(1) if m_tag else "1"
            expr = re.sub(r"\\tag\{\d+\}", "", inner).strip()
            add_display_equation(doc, expr, eq_num)
            i += 1
            continue

        # 图片 (![alt](path))
        m_img = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if m_img:
            rel_path = m_img.group(2).strip()
            img_path = (DRAFT_MD.parent / rel_path).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.line_spacing = 1.0
                p_img.paragraph_format.keep_with_next = True
                run_img = p_img.add_run()
                run_img.add_picture(str(img_path), width=Cm(14.5))
            else:
                print(f"[WARN] Missing image: {img_path}")
            i += 1
            continue

        # 图注 (*图 X ...*)
        if stripped.startswith("*图 ") and stripped.endswith("*"):
            cap_text = stripped[1:-1].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, cap_text, "宋体", "Times New Roman", 10.5, base_bold=False, allow_cite_sup=False)
            i += 1
            continue

        # 表题 (**表 X ...** 或 **附表 ...**)
        if stripped.startswith("**表 ") or stripped.startswith("**附表 "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, stripped, "宋体", "Times New Roman", 10.5, base_bold=False, allow_cite_sup=False)
            i += 1
            continue

        # Markdown 表格
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            headers, rows, next_i = parse_markdown_table(lines, i)
            # 宽表格（>=7列）用 8.5pt 保证单行不挤压，常规表用 9.5pt
            f_sz = 8.5 if len(headers) >= 7 else 9.5
            add_academic_table(doc, headers, rows, font_size=f_sz)
            i = next_i
            continue

        # 参考文献条目
        if in_references and re.match(r"^\[\d+\]", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.left_indent = Pt(21)
            p.paragraph_format.first_line_indent = Pt(-21)
            r = p.add_run(stripped)
            set_run_font(r, "宋体", "Times New Roman", 10.5)
            i += 1
            continue

        # 有序/无序列表项或普通正文段落
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.5
        if stripped.startswith("- "):
            p.paragraph_format.left_indent = Pt(24)
            p.paragraph_format.first_line_indent = Pt(0)
            add_formatted_runs(p, "• " + stripped[2:].strip(), "宋体", "Times New Roman", 12)
        else:
            p.paragraph_format.first_line_indent = Pt(24)  # 首行缩进 2 字符
            add_formatted_runs(p, stripped, "宋体", "Times New Roman", 12)
        i += 1

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"[OK] Word 文档已生成: {OUT_DOCX}")

    # 尝试使用本机 Microsoft Word COM 自动导出 PDF
    try:
        import win32com.client

        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        wdoc = word.Documents.Open(str(OUT_DOCX.resolve()), ReadOnly=True)
        wdoc.SaveAs(str(OUT_PDF.resolve()), FileFormat=17)  # 17 = wdFormatPDF
        wdoc.Close(False)
        word.Quit()
        print(f"[OK] PDF 文档已导出: {OUT_PDF}")
    except Exception as e:
        print(f"[WARN] 自动导出 PDF 失败（可直接在 Word 中另存为 PDF）: {e}")


if __name__ == "__main__":
    main()
