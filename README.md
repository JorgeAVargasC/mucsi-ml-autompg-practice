# mucsi-ml-autompg-practice

Predice `mpg` (consumo) del dataset **Auto MPG** con un pipeline de scikit-learn (`DummyRegressor` vs. `KNeighborsRegressor`, MAE en CV de 3 folds), registra todo en **MLflow** y lo sirve con **FastAPI**.

## TL;DR

```bash
pip install -r requirements.txt
bash up.sh                                  # MLflow :5000 + API :8000
python train.py --model knn                 # entrena y registra en MLflow
cp artifacts/candidate.json selection.json  # elige ese run como modelo
python predict.py                           # descarga el modelo seleccionado
pytest                                      # tests de la API
```

> La API carga el modelo al arrancar. Si todavía no corriste `predict.py`, va a fallar: córrelo y vuelve a lanzar `up.sh`.

## Comandos

| Qué                                         | Comando                                      |
| ------------------------------------------- | -------------------------------------------- |
| Instalar                                    | `pip install -r requirements.txt`            |
| Levantar MLflow + API                       | `bash up.sh`                                 |
| Otro host para MLflow (fuera de Codespaces) | `MLFLOW_HOST=mi.host bash up.sh`             |
| Entrenar baseline                           | `python train.py --model dummy`              |
| Entrenar KNN                                | `python train.py --model knn --neighbors 10` |
| Seleccionar modelo                          | `cp artifacts/candidate.json selection.json` |
| Descargar modelo seleccionado               | `python predict.py`                          |
| Tests                                       | `pytest`                                     |

## URLs

- MLflow UI → http://localhost:5000
- API docs (Swagger) → http://localhost:8000/docs
- Health → http://localhost:8000/health

## Probar la API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cylinders":4,"displacement":140.0,"horsepower":90.0,"weight":2500.0,"acceleration":75.0,"model_year":78,"origin":"usa"}'
```

```json
{ "prediction_mpg": 25.5, "model_run_id": "4bfac808...", "unit": "mpg" }
```

`origin` ∈ `usa | europe | japan` · `model_year` 70–85 · `horsepower` opcional · campos extra → `422`.

## Archivos

```
model.py        # limpieza de datos + construir_pipeline
train.py        # CV, entrenamiento, log en MLflow → artifacts/candidate.json
predict.py      # descarga y valida el modelo de selection.json
api.py          # FastAPI: /, /health, /predict
selection.json  # run de MLflow elegido para servir
up.sh           # arranca MLflow y la API
tests/          # tests de la API
```

## Análisis del modelo

Ejecutar: python audit.py; python explain.py; python monitor.py

Resultados: reports/\*. Limites y decisiones: MODELO.md
Test ya utilizado para diagnostico; no reutilizar para seleccionar otro modelo
