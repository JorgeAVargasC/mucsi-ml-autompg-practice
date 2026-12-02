from functools import partial
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient

from api import app
from audit import context, save
from model import INPUTS, EXAMPLE

ORIGINS = {"usa": 0, "europe": 1, "japan": 2}
REVERSE_ORIGINS = {v: k for k, v in ORIGINS.items()}
SCENARIOS = ["control", "weight3000"]

COLORS = {
    "bg": "#FFFFFF",
    "text": "#0F172A",  # Slate 900
    "muted": "#64748B",  # Slate 500
    "positive": "#0284C7",  # Sky 600 (alto contraste con texto blanco)
    "negative": "#E11D48",  # Rose 600 (alto contraste con texto blanco)
    "grid": "#E2E8F0",  # Slate 200
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": COLORS["grid"],
            "axes.labelcolor": COLORS["muted"],
            "axes.titlecolor": COLORS["text"],
            "axes.grid": True,
            "axes.grid.axis": "x",  # Solo líneas verticales sutiles
            "grid.color": COLORS["grid"],
            "grid.linestyle": ":",
            "grid.alpha": 0.8,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["text"],
            "text.color": COLORS["text"],
            "font.sans-serif": ["Inter", "Segoe UI", "Roboto", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
        }
    )


def plot_values(
    values: shap.Explanation,
    vehicles: list[dict[str, Any]],
    output_dir: Path | str = "reports/shap",
) -> list[Path]:
    set_style()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []

    for i, (name, vehicle) in enumerate(zip(SCENARIOS, vehicles)):
        explanation = shap.Explanation(
            values=values.values[i],
            base_values=values.base_values[i],
            data=np.array([vehicle[f] for f in INPUTS], dtype=object),
            feature_names=INPUTS,
        )

        shap.plots.waterfall(explanation, max_display=len(INPUTS), show=False)
        fig, ax = plt.gcf(), plt.gca()
        fig.set_size_inches(9.5, 5.0)
        fig.set_dpi(150)

        # Minimalismo: ocultar bordes superior, derecho e izquierdo
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["grid"])
        ax.tick_params(axis="y", length=0)

        # Recolorear flechas de SHAP
        for artist in [*ax.patches, *ax.collections]:
            fc = artist.get_facecolor()
            if len(fc) == 0:
                continue
            rgba = fc[0] if fc.ndim > 1 else fc
            if rgba[3] > 0:
                color = COLORS["positive"] if rgba[0] > rgba[2] else COLORS["negative"]
                artist.set_facecolor(color)
                artist.set_edgecolor(color)
                artist.set_alpha(0.95)

        # Texto blanco dentro de las barras y gris suave en anotaciones
        for text in ax.texts:
            content = text.get_text().strip()
            if content.startswith(("+", "−", "-")):
                text.set_color("#FFFFFF")
                text.set_fontweight("bold")
            else:
                text.set_color(COLORS["muted"])
            text.set_fontsize(9)

        pred_mpg = values.base_values[i] + values.values[i].sum()
        ax.set_title(
            f"SHAP · {name.upper()} — Predicción: {pred_mpg:.2f} MPG",
            pad=26,
            loc="left",
        )
        ax.xaxis.set_label_position("bottom")
        ax.set_xlabel("Impacto en la predicción (MPG)", labelpad=10)

        file_path = out_path / f"shap_{name}.png"
        fig.savefig(file_path, bbox_inches="tight", facecolor=COLORS["bg"])
        plt.close(fig)
        saved_files.append(file_path)

    return saved_files


def consult_api(vehicles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    with TestClient(app) as client:
        results = []
        for v in vehicles:
            r = client.post("/predict", json=v)
            if r.status_code == 422:
                print("Payload enviado:", v)
                print("Detalle 422:", r.json())
            r.raise_for_status()
            results.append(r.json())
        return results


def encode(df: pd.DataFrame) -> np.ndarray:
    encoded = df[INPUTS].copy()
    encoded["origin"] = encoded["origin"].map(ORIGINS)
    return encoded.to_numpy(dtype=float)


def predict_shap(model: Any, matrix: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(matrix, columns=INPUTS)
    df["origin"] = df["origin"].map(REVERSE_ORIGINS)
    if df["origin"].isna().any():
        raise ValueError("Código de origen no reconocido en la matriz.")
    return model.predict(df)


def calculate_shap(
    model: Any,
    dev: pd.DataFrame,
    vehicles: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> shap.Explanation:
    sample = encode(dev.sample(24, random_state=42))
    matrix = encode(pd.DataFrame(vehicles))
    preds = np.array([r["prediction_mpg"] for r in answers])

    predictor = partial(predict_shap, model)
    np.testing.assert_allclose(predictor(matrix), preds, rtol=1e-5)

    explainer = shap.PermutationExplainer(
        predictor, sample, feature_names=INPUTS, seed=42
    )
    values = explainer(matrix, max_evals=75)

    np.testing.assert_allclose(
        values.base_values + values.values.sum(axis=1), preds, rtol=1e-5
    )
    return values


if __name__ == "__main__":
    model, selection, dev, _ = context()
    vehicles = [EXAMPLE, {**EXAMPLE, "weight": 3000.0}]

    answers = consult_api(vehicles)
    shap_values = calculate_shap(model, dev, vehicles, answers)
    plots = plot_values(shap_values, vehicles)

    report = {
        "scenarios": {
            name: {
                "input": v,
                "prediction_mpg": ans["prediction_mpg"],
                "base_value": float(base),
                "contributions": dict(zip(INPUTS, vals.tolist())),
                "plot_path": str(plot),
            }
            for name, v, ans, base, vals, plot in zip(
                SCENARIOS,
                vehicles,
                answers,
                shap_values.base_values,
                shap_values.values,
                plots,
            )
        }
    }

    save("explain", selection, report)
