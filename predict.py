import json
from pathlib import Path
import shutil

import mlflow
import numpy as np
import pandas as pd

from model import EXAMPLE

SELECTION = "selection.json"


def load_model():
    dst = Path("artifacts/selected_model")
    root_selection_path = Path(SELECTION)
    copy_selection_path = dst / SELECTION

    if not root_selection_path.exists():
        raise FileNotFoundError(
            f"No se encontró {root_selection_path}. Crea o copia selection.json antes de ejecutar predict.py."
        )
    if not copy_selection_path.exists():
        raise FileNotFoundError(
            f"No se encontró {copy_selection_path}. Descarga primero el modelo seleccionado."
        )

    selection = json.loads(root_selection_path.read_text(encoding="utf-8"))
    copy = json.loads(copy_selection_path.read_text(encoding="utf-8"))

    if copy["run_id"] != selection["run_id"]:
        raise RuntimeError("It is another selection")

    model = mlflow.sklearn.load_model(str(dst))
    control = float(model.predict(pd.DataFrame([EXAMPLE]))[0])

    if not np.isclose(control, selection["prediction_control"], rtol=1e-9, atol=1e-9):
        raise RuntimeError("It does not match")

    return model, selection


def download_selected_model(tracking_uri="http://127.0.0.1:5000"):
    root_selection_path = Path(SELECTION)
    if not root_selection_path.exists():
        raise FileNotFoundError(
            f"No se encontró {root_selection_path}. Crea o copia selection.json antes de descargar."
        )

    selection = json.loads(root_selection_path.read_text(encoding="utf-8"))
    dst = Path("artifacts/selected_model")
    copy_selection_path = dst / SELECTION

    if not copy_selection_path.exists() or (
        json.loads(copy_selection_path.read_text(encoding="utf-8")).get("run_id")
        != selection["run_id"]
    ):
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(tracking_uri)
        src = mlflow.artifacts.download_artifacts(
            artifact_uri=selection["model_uri"], dst_path="artifacts"
        )
        shutil.copytree(src, dst, dirs_exist_ok=True)
        (dst / SELECTION).write_text(json.dumps(selection, indent=2), encoding="utf-8")

    return load_model()


if __name__ == "__main__":
    model, selection = download_selected_model()
    print(model.predict(pd.DataFrame([EXAMPLE])), selection["run_id"])
