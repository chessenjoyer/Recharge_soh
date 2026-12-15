"""Shared Word table, heading and citation formatting."""

import re

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def table(doc, headers, records, widths, *, size=10, padding=3):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.autofit = False
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, width in zip(tbl.columns, widths, strict=True):
        col.width = Inches(width)
    for i, row in enumerate([headers, *records]):
        cells = tbl.rows[0].cells if i == 0 else tbl.add_row().cells
        for j, (cell, value, width) in enumerate(zip(cells, row, widths, strict=True)):
            cell.width = Inches(width)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(padding)
            p.paragraph_format.space_before = Pt(padding)
            if j and i:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if width < 1.8 else WD_ALIGN_PARAGRAPH.LEFT
            for fragment in re.split(r"(\*\*.*?\*\*)", str(value)):
                if fragment:
                    run = p.add_run(fragment.strip("*"))
                    run.font.size = Pt(size)
                    run.bold = i == 0 or fragment.startswith("**")
            if i == 0 or i % 2 == 0:
                fill = OxmlElement("w:shd")
                fill.set(qn("w:fill"), "D6E3E8" if i == 0 else "F1F5F6")
                cell._tc.get_or_add_tcPr().append(fill)
        if i == 0:
            tbl.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        tbl.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def page(doc, title):
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.page_break_before = True


def source_link(paragraph, url, title="Источник"):
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "185571")
    properties.append(color)
    run.append(properties)
    label = OxmlElement("w:t")
    label.text = title
    run.append(label)
    link.append(run)
    paragraph.add_run(" ")
    paragraph._p.append(link)
