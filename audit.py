import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from model import INPUTS, TARGET, URL_VEHICLES

from predict import load_model


def context():
    model, selection = load_model()
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = artifacts_dir / "data_s17.csv"

    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL_VEHICLES, timeout=30) as answer:
            content = answer.read()
        path.write_bytes(content)

    # Guardamos el hash real del dataset en selection para que save() lo registre en los reportes
    selection["data_sha256"] = hashlib.sha256(content).hexdigest()

    data = pd.read_csv(io.BytesIO(content))

    dev, test = train_test_split(
        data, test_size=0.20, random_state=selection.get("random_state", 42)
    )

    return model, selection, dev, test


def save(name, selection, result):
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "run_id": selection.get(
            "run_id", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ),
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data_sha256": selection.get("data_sha256"),
        "model_params": selection.get("params", {}),
        "result": result,
    }

    output_path = reports_dir / f"{name}.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path


def evaluate(model, selection, test):
    pred = model.predict(test[INPUTS])
    rows = test.assign(error_abs=abs(pred - test[TARGET]))

    groups = rows.groupby("origin").agg(
        n=(TARGET, "size"), mae_mpg=("error_abs", "mean")
    )

    metrics = {
        "mae_mpg": float(mean_absolute_error(test[TARGET], pred)),
        "rmse_mpg": float(root_mean_squared_error(test[TARGET], pred)),
        "r2": float(r2_score(test[TARGET], pred)),
        "by_origin": {
            origin: {
                "n": int(row["n"]),
                "mae_mpg": float(row["mae_mpg"]),
            }
            for origin, row in groups.iterrows()
        },
    }

    save("evaluation", selection, metrics)
    print(pd.Series(metrics).round(3))
    print(groups.round(3))
    return metrics


def global_importance(model, selection, test):
    importances = permutation_importance(
        model,
        test[INPUTS],
        test[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=8,
        random_state=42,
        n_jobs=1,
    )

    table = (
        pd.DataFrame(
            {
                "feature": INPUTS,
                "importance_mean": importances.importances_mean,
                "importance_std": importances.importances_std,
            },
            index=INPUTS,
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    save("permutation", selection, table.to_dict(orient="records"))
    print(table.round(3))

    # --- Gráfica con diseño moderno ---
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    ordered = table.iloc[::-1].reset_index(drop=True)
    n_features = len(ordered)

    # Paleta moderna (Indigo / Slate)
    bg_color = "#FFFFFF"
    text_primary = "#0F172A"
    text_secondary = "#64748B"
    grid_color = "#E2E8F0"
    bar_highlight = "#4F46E5"  # Indigo vibrante para la variable principal
    bar_default = "#818CF8"  # Indigo suave para el resto
    err_color = "#334155"

    colors = [
        bar_highlight if i == n_features - 1 else bar_default for i in range(n_features)
    ]

    fig, ax = plt.subplots(figsize=(9, 0.65 * n_features + 2.2), dpi=200)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    # Barras horizontales con bordes redondeados y barras de error sutiles
    bars = ax.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"],
        height=0.58,
        color=colors,
        edgecolor="none",
        zorder=3,
        error_kw={
            "ecolor": err_color,
            "elinewidth": 1.3,
            "capsize": 3.5,
            "capthick": 1.3,
            "alpha": 0.85,
        },
    )

    # Etiquetas de valor al final de cada barra + error
    max_val = (ordered["importance_mean"] + ordered["importance_std"]).max()
    offset = max_val * 0.025

    for bar, mean_val, std_val in zip(
        bars, ordered["importance_mean"], ordered["importance_std"]
    ):
        ax.text(
            mean_val + std_val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_val:.2f} ± {std_val:.2f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="medium",
            color=text_primary,
        )

    # Limpieza de bordes (spines) y rejilla vertical
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_color)
    ax.spines["bottom"].set_visible(False)

    ax.xaxis.grid(True, linestyle="--", alpha=0.8, color=grid_color, zorder=0)
    ax.set_axisbelow(True)

    # Ajustar límite X para que quepan las etiquetas numéricas sin cortarse
    ax.set_xlim(0, max_val * 1.24)

    # Tipografía y colores de ejes
    ax.tick_params(axis="y", labelsize=10.5, colors=text_primary, length=0, pad=10)
    ax.tick_params(axis="x", labelsize=9.5, colors=text_secondary, length=0)
    ax.set_xlabel(
        "Incremento medio en MAE (mpg)",
        fontsize=10,
        fontweight="medium",
        color=text_secondary,
        labelpad=10,
    )

    # Título y subtítulo alineados a la izquierda
    ax.text(
        0,
        1.11,
        "Importancia por permutación",
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        color=text_primary,
    )
    ax.text(
        0,
        1.04,
        "Impacto en el error absoluto medio (MAE) en el conjunto de test · 8 repeticiones",
        transform=ax.transAxes,
        fontsize=9.5,
        color=text_secondary,
    )

    fig.tight_layout()
    fig.savefig(
        reports_dir / "permutation.png",
        dpi=200,
        bbox_inches="tight",
        facecolor=bg_color,
    )
    plt.close(fig)

    return table


def main():
    model, selection, dev, test = context()
    evaluate(model, selection, test)
    global_importance(model, selection, test)


if __name__ == "__main__":
    main()
