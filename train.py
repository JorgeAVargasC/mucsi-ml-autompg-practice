import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import KFold, cross_val_score, train_test_split

import mlflow
import mlflow.sklearn

from model import EXAMPLE, INPUTS, SEED, URL_VEHICLES, construir_pipeline


def train(name, neighbors):
    with urlopen(URL_VEHICLES, timeout=30) as res:
        content = res.read()
    digest = hashlib.sha256(content).hexdigest()
    data = pd.read_csv(io.BytesIO(content))

    dev, _ = train_test_split(data, test_size=0.2, random_state=SEED)
    X, y = dev[INPUTS], dev["mpg"]

    folds = list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(X))

    pipeline = construir_pipeline(name, neighbors)

    maes = -cross_val_score(
        pipeline,
        X,
        y,
        cv=folds,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        error_score="raise",
    )

    pipeline.fit(X, y)

    example = pd.DataFrame([EXAMPLE])
    for col in example.columns.difference(["origin"]):
        example[col] = example[col].astype(float)

    return pipeline, maes, digest, example


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["dummy", "knn"], default="knn")
    parser.add_argument("--neighbors", type=int, default=5)
    args = parser.parse_args()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("AUTO MPG")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    with mlflow.start_run() as run:
        pipeline, maes, digest, example = train(args.model, args.neighbors)

        params = {"model": args.model, "seed": SEED, "folds": 3}
        if args.model == "knn":
            params["neighbors"] = args.neighbors

        mlflow.log_params(params)
        mlflow.log_metrics({"mae_cv": float(maes.mean()), "std_cv": float(maes.std())})
        mlflow.set_tags({"git_commit": commit, "data_sha256": digest})
        mlflow.log_dict({"mae_for_fold": maes.tolist()}, "cv.json")

        info = mlflow.sklearn.log_model(
            pipeline,
            name="pipeline",
            code_paths=["model.py"],
            input_example=example,
            pip_requirements=["scikit-learn", "pandas", "mlflow"],
        )

        candidate = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "params": params,
            "mae_cv": float(maes.mean()),
            "datos_sha256": digest,
            "git_commit": commit,
            "prediction_control": float(pipeline.predict(example)[0]),
        }

    Path("artifacts").mkdir(exist_ok=True)
    path = Path("artifacts") / "candidate.json"
    path.write_text(json.dumps(candidate, indent=2), encoding="utf-8")

    print(
        {
            "model": args.model,
            "neighbors": args.neighbors if args.model == "knn" else None,
            "mae_cv": float(maes.mean()),
            "std": float(maes.std()),
            "sha256": digest,
            "prediction_example": float(pipeline.predict(example)[0]),
        }
    )
