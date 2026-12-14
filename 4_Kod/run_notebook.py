import base64
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import os
from pathlib import Path
import sys

import nbformat as nbf

path = Path(sys.argv[1]).resolve()
notebook = nbf.read(path, as_version=4)
os.chdir(Path(__file__).resolve().parent)


class LogCapture(StringIO):
    def write(self, message):
        sys.__stdout__.write(message)
        sys.__stdout__.flush()
        return super().write(message)


def append_stream():
    if stream.tell():
        cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=stream.getvalue()))
        stream.seek(0)
        stream.truncate(0)


def display(value):
    append_stream()
    if hasattr(value, "savefig"):
        figure_bytes = BytesIO()
        value.savefig(figure_bytes, format="png", dpi=105)
        data = {"image/png": base64.b64encode(figure_bytes.getvalue()).decode()}
    else:
        data = {"text/html": value.to_html(), "text/plain": value.to_string()}
    cell.outputs.append(nbf.v4.new_output("display_data", data=data))


scope = {"__name__": "__main__", "display": display}
for count, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), 1):
    stream = LogCapture()
    cell.execution_count = count
    cell.outputs = []
    with redirect_stdout(stream):
        exec(compile(cell.source, f"<cell {count}>", "exec"), scope)
    append_stream()
nbf.validate(notebook)
nbf.write(notebook, path)
