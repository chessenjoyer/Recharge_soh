"""Refresh the published Liu summary in the standalone notebook and run it."""

import argparse
import ast
from contextlib import chdir
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.pylabtools import print_figure
from IPython.display import Image, display
from IPython.utils.capture import capture_output

from soh.release.summary import read_best_observed, table71_lines
from soh.constants import REFRESH_NOTEBOOK_DEFAULT as DEFAULT


def refresh_summary(notebook):
    matches = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for node in ast.parse(cell.source).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "best_snapshot"
                                                     for t in node.targets):
                matches.append((cell, node))
    if len(matches) != 1:
        raise ValueError("Expected exactly one Liu summary snapshot in the notebook")
    rows = read_best_observed()
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    cell, snapshot = matches[0]
    lines = cell.source.splitlines(keepends=True)
    records = "".join(f"    {record!r}\n" for record in buffer.getvalue().splitlines(keepends=True))
    statement = f"best_snapshot = (\n{records})\n"
    lines[snapshot.lineno - 1:snapshot.end_lineno] = [statement]
    cell.source = "".join(lines)


def refresh(path):
    notebook = nbformat.read(path, as_version=4)
    refresh_summary(notebook)
    shell = InteractiveShell.instance()

    def show_figures(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            display(Image(data=print_figure(figure, fmt="png")))
            plt.close(figure)

    count = 0
    with TemporaryDirectory(prefix=".notebook-build-", dir=path.parent) as temp:
        root = Path(temp)
        with chdir(root), patch.object(plt, "show", show_figures):
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                with capture_output() as captured:
                    result = shell.run_cell(cell.source, store_history=False)
                result.raise_error()
                count += 1
                cell.execution_count = count
                cell.outputs = [
                    nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
                    for item in captured.outputs
                ]
                if captured.stdout:
                    cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
                if captured.stderr:
                    raise RuntimeError(captured.stderr)
        expected = [[field.strip().strip("*") for field in line.strip("|").split("|")]
                    for line in table71_lines()[2:]]
        if shell.user_ns["final_result"].reset_index().to_numpy().tolist() != expected:
            raise ValueError("The executed notebook table differs from the published Liu table")
        nbformat.validate(notebook)
        staged = root / path.name
        nbformat.write(notebook, staged)
        staged.replace(path)
    print(f"Updated {path.name}. {count} code cells ran and the Liu table matches the README generator.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT)
    refresh(parser.parse_args().notebook.resolve())
