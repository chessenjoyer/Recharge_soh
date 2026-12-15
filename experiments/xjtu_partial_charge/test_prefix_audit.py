from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def test_empty_archive_cannot_pass_prefix_audit(tmp_path):
    archive = tmp_path / "empty.zip"
    with ZipFile(archive, "w"):
        pass
    output = tmp_path / "audit.csv"
    script = Path(__file__).with_name("check_prefix.py")
    result = subprocess.run([sys.executable, str(script), "--archive", str(archive),
                             "--output", str(output)], capture_output=True)
    assert result.returncode != 0 and b"six distinct reference battery files" in result.stderr
    assert not output.exists()
