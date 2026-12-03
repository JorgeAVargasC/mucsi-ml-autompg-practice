import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from audit import context, save
from model import INPUTS

POLICIES = {
    "n_min": 20,
    "z_max_weight": 0.5,
    "hp_max_missing": 0.10,
    "mae_max_mpg": 3.0,
}


def review(model, reference, dev, y):
    if len(dev) < POLICIES["n_min"]:
        return {
            "n": len(dev),
            "alerts": ["too_few_rows"],
            "mae_mpg": None,
        }

    ref_weight = reference["weight"]
    z = abs(dev["weight"].mean() - ref_weight.mean())
    z = float(z / ref_weight.std(ddof=0))

    nulls = float(dev["horsepower"].isna().mean())

    mae = (
        None if y is None else float(mean_absolute_error(y, model.predict(dev[INPUTS])))
    )

    alerts = []

    if z > POLICIES["z_max_weight"]:
        alerts.append("weight_change")
    if nulls > POLICIES["hp_max_missing"]:
        alerts.append("high_missing_hp")
    if mae is not None and mae > POLICIES["mae_max_mpg"]:
        alerts.append("high_mae_mpg")

    return {
        "n": len(dev),
        "alerts": alerts,
        "z_weight": z,
        "nulls_hp": nulls,
        "mae_mpg": mae,
    }


def simulate(model, selection, dev, test):
    X = test[INPUTS].copy()

    scenarios = {
        "control": (X.copy(), test.mpg.to_numpy()),
        "weight_without_labels": (X.assign(weight=X.weight + 1200), None),
        "error_with_labels": (X.copy(), test.mpg.to_numpy() + 6),
        "missing_hp": (X.assign(horsepower=np.nan), None),
    }

    results = {}
    for name, (scenario_inputs, scenario_y) in scenarios.items():
        results[name] = review(model, dev, scenario_inputs, scenario_y)

    save(
        "monitoring",
        selection,
        {
            "simulation": True,
            "policies": POLICIES,
            "scenarios": results,
        },
    )

    print(pd.DataFrame(results).T)


if __name__ == "__main__":
    model, selection, dev, test = context()
    simulate(model, selection, dev, test)
