from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from soh.constants import SUPERVISOR_REPORT_NAME
from soh.release.check_release import REPO, check_supervisor_report


@pytest.mark.parametrize(("heading", "error"), [
    ("Режим XJTU", "XJTU held-out test table"), ("Функция потерь", "Wang loss table"),
    ("Режим оценочной батареи в обучении", "regime transfer table"), ("Принятый заряд", "partial charge table"),
])
def test_release_rejects_changed_metric_in_valid_word_file(tmp_path, heading, error):
    source = REPO / "benchmarks/reports" / SUPERVISOR_REPORT_NAME
    target = tmp_path / "report.docx"
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(source) as src, ZipFile(target, "w") as output:
        for item in src.infolist():
            contents = src.read(item)
            if item.filename == "word/document.xml":
                root = ElementTree.fromstring(contents)
                table = next(t for t in root.findall(".//w:tbl", ns)
                             if "".join(t.find("w:tr/w:tc", ns).itertext()) == heading)
                cell = table.findall("w:tr", ns)[-1].findall("w:tc", ns)[-1]
                cell.find(".//w:t", ns).text = "9,9999"
                contents = ElementTree.tostring(root, encoding="utf-8")
            output.writestr(item, contents)
    with pytest.raises(ValueError, match=error):
        check_supervisor_report(target, REPO)
