# Auto MPG — Model Card

| Campo                 | Valor                                                      |
| :-------------------- | :--------------------------------------------------------- |
| **Revisión / Run ID** | `2026-12-03` / `[run_id]`                                  |
| **Artefactos**        | `selection.json` (`model_uri`, `data_sha256`)              |
| **Owners**            | `[tech]` (Técnico) · `[product_or_ml_owner]` (Producto/ML) |

---

## 1. Alcance y Contrato

| Dimensión            | Especificación                                                         |
| :------------------- | :--------------------------------------------------------------------- |
| **Uso**              | Estimación orientativa en vehículos históricos comparables.            |
| **Fuera de alcance** | Vehículos actuales, eléctricos y certificación oficial.                |
| **Inputs**           | `weight` (`lb`), `horsepower` (`hp` / `null`), `model_year` (`70–82`). |
| **Output**           | `mpg` (continuo).                                                      |

---

## 2. Evaluación (`318` dev / `80` test · semilla `selection.json`)

| Segmento   | $n$ | MAE (`mpg`) | RMSE | $R^2$ | Notas                                                       |
| :--------- | :-: | :---------: | :--: | :---: | :---------------------------------------------------------- |
| **Global** | 80  |    1,87     | 2,30 | 0,981 | Permutación y SHAP = descriptivos, no causales.             |
| **USA**    | 53  |    1,69     |  —   |   —   | Grupo mayoritario.                                          |
| **Europe** | 14  |    2,51     |  —   |   —   | Muestra pequeña (revisión de cobertura, sin cert. equidad). |
| **Japan**  | 13  |    1,90     |  —   |   —   | Muestra pequeña (revisión de cobertura, sin cert. equidad). |

---

## 3. Vigilancia y Respuesta (Ref: dev histórico · Lote: `80`, mín: `20`)

| Alerta             | Umbral           | Acción                                            |
| :----------------- | :--------------- | :------------------------------------------------ |
| **Sin alertas**    | En rango         | Mantener alcance y procesar siguiente lote.       |
| **Deriva peso**    | `abs(Δμ) > 0,5σ` | Revisar unidades/cobertura y pedir etiquetas.     |
| **Nulos potencia** | `> 10%`          | Revisar ingesta antes del siguiente lote.         |
| **Error alto**     | `MAE > 3 mpg`    | Validar etiquetas; restringir uso si se confirma. |

> **Regla:** El técnico investiga antes del siguiente lote; el responsable autoriza cambios.

---

## 4. Cambios y Trazabilidad

| Aspecto        | Regla                                                                       |
| :------------- | :-------------------------------------------------------------------------- |
| **Promoción**  | Requiere tests + evaluación independiente (`test` actual ya diagnosticado). |
| **Rollback**   | Conservar modelo anterior validado y compatible.                            |
| **Evidencias** | `reports/*` · Logs en prod por fecha, lote y versión.                       |
| **Etiquetas**  | Cruzar por `prediction_id`; vigilar cobertura y retraso (_lag_).            |
