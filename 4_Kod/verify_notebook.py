import base64
from io import BytesIO
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parent.parent
nb = nbf.read(root / "outputs" / "Fashion_MNIST_Dropout.ipynb", as_version=4)
nbf.validate(nb)
cells = [cell for cell in nb.cells if cell.cell_type == "code"]
assert [cell.execution_count for cell in cells] == list(range(1, len(cells) + 1))
outputs = [output for cell in cells for output in cell.outputs]
assert all(output.output_type != "error" for output in outputs)
charts = [
    output.data["image/png"]
    for output in outputs if output.output_type == "display_data" and "image/png" in output.data
]
assert len(charts) == 2
for encoded in charts:
    with Image.open(BytesIO(base64.b64decode(encoded))) as figure:
        assert figure.width > 1000 and figure.height > 400
        figure.verify()

results = root / "work" / "dropout_results"
runs = pd.read_csv(results / "deneyler.csv")
curves = pd.read_csv(results / "ogrenme_egrileri.csv")
summary = pd.read_csv(results / "ozet.csv", index_col="ayar")
assert len(runs) == 21 and len(summary) == 7
assert runs.groupby("ayar")["tohum"].nunique().eq(3).all()
assert len(curves) == 21 * 12 and curves.groupby(["ayar", "tohum"])["epoch"].nunique().eq(12).all()
assert np.allclose(runs["egitim"] - runs["test"], runs["fark"])
assert np.allclose(summary["test"], runs.groupby("ayar")["test"].mean().reindex(summary.index))
assert np.allclose(summary["fark"], runs.groupby("ayar")["fark"].mean().reindex(summary.index))
print(summary.round(3).to_string())
print("21 eğitim, 252 epoch kaydı, 7 ayar ve iki gömülü grafik doğrulandı.")
