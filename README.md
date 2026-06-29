# Diagnóstico Temprano de Diabetes — MLP

Demo web interactivo de un **Perceptrón Multicapa (MLP)** que clasifica riesgo de diabetes
tipo 2 a partir de 8 variables clínicas (dataset *Pima Indians Diabetes*).

**Sistemas Inteligentes — Universidad CAECE**
Integrantes: Tiago Roccatagliata · Fausto Villegas · Fabrizio Bellinvia

El demo corre **100 % en el navegador**: el *forward pass* de la red está implementado a mano
en JavaScript puro (sin TensorFlow.js ni backend). La visualización usa **D3.js v7**.

Arquitectura: `8 → 12 (ReLU) → 8 (ReLU) → 2 (softmax)`.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `index.html` | App autocontenida (HTML + CSS + JS embebidos). |
| `model.json` | Pesos del modelo, escalador, métricas y curvas. **Es el único archivo que reemplazás** con los datos reales del entrenamiento. |
| `README.md` | Este archivo. |

El código lee **todo** dinámicamente de `model.json` (número de capas, dimensiones, rangos de los
sliders, curvas). Podés sustituir `model.json` por los pesos reales **sin tocar el JavaScript**,
siempre que respetes la estructura.

## Cómo abrirlo

- **Doble click en `index.html`** → funciona directamente. Como los navegadores bloquean
  `fetch()` sobre `file://`, la app usa una **copia embebida** del modelo (idéntica a `model.json`).
- **Para probar tu `model.json` reemplazado**, servís la carpeta con un servidor local (así el
  `fetch` sí carga el archivo nuevo):

  ```bash
  cd TP-viz
  python3 -m http.server 8000
  # abrí http://localhost:8000
  ```

## Deploy en GitHub Pages

1. Subí los archivos a un repositorio de GitHub (rama `main`).
2. **Settings → Pages → Build and deployment → Source: Deploy from a branch**.
3. Elegí la rama `main` y la carpeta `/ (root)`. Guardá.
4. En 1–2 minutos queda publicado en `https://<usuario>.github.io/<repo>/`.

Servido por GitHub Pages el `fetch('model.json')` funciona normalmente, así que la página usa
siempre tu `model.json` (no la copia embebida).

## Reemplazar el modelo de ejemplo por el real (desde el Colab)

> El `model.json` incluido es de **ejemplo**: los pesos están diseñados para dar predicciones
> coherentes (subir Glucosa o IMC sube la probabilidad de diabetes) y las curvas ROC/PR están
> ancladas a la matriz de confusión real del informe, pero **no** son los pesos entrenados.

Al final de tu notebook de Colab (con `mlp` = `MLPClassifier` ya entrenado y `scaler` el
`StandardScaler`), corré:

```python
import json, numpy as np
from sklearn.metrics import (roc_curve, precision_recall_curve,
                             roc_auc_score, average_precision_score, confusion_matrix)

FEATURES = ["Embarazos","Glucosa","PresionArterial","GrosorPiel",
            "Insulina","IMC","FuncionPedigri","Edad"]

# Rangos clínicos de los sliders (mantené o ajustá a gusto)
FEATURE_RANGES = {
  "Embarazos":       {"min":0,   "max":17,  "step":1,    "default":3},
  "Glucosa":         {"min":40,  "max":200, "step":1,    "default":120},
  "PresionArterial": {"min":40,  "max":120, "step":1,    "default":70},
  "GrosorPiel":      {"min":7,   "max":99,  "step":1,    "default":20},
  "Insulina":        {"min":15,  "max":846, "step":1,    "default":80},
  "IMC":             {"min":15,  "max":60,  "step":0.1,  "default":32},
  "FuncionPedigri":  {"min":0.08,"max":2.4, "step":0.01, "default":0.47},
  "Edad":            {"min":21,  "max":81,  "step":1,    "default":33},
}

# Probabilidades del TEST set (clase positiva = diabetes = 1)
proba = mlp.predict_proba(X_test)[:, 1]

# Matriz de confusión y métricas al umbral 0.50
cm = confusion_matrix(y_test, (proba >= 0.5).astype(int))   # [[VN,FP],[FN,VP]]

# Curvas ROC y PR (¡las reales!, así el punto de operación condice con la matriz)
fpr, tpr, t_roc = roc_curve(y_test, proba)
prec, rec, t_pr = precision_recall_curve(y_test, proba)

model = {
  "feature_names": FEATURES,
  "layer_sizes":   [X_train.shape[1], *[c.shape[1] for c in mlp.coefs_]],
  "scaler_mean":   scaler.mean_.tolist(),
  "scaler_scale":  scaler.scale_.tolist(),
  "coefs":         [c.tolist() for c in mlp.coefs_],        # lista de matrices de pesos por capa
  "intercepts":    [b.tolist() for b in mlp.intercepts_],   # bias por capa
  "feature_ranges": FEATURE_RANGES,
  "loss_curve":    list(map(float, mlp.loss_curve_)),       # pérdida por época
  "metrics": {
      "confusion": cm.tolist(),
      "accuracy":  float((cm[0,0]+cm[1,1]) / cm.sum()),
      "f1":        {"Sano": 0.80, "Diabetes": 0.62},        # tomá los de classification_report
      "support":   {"Sano": int(cm[0].sum()), "Diabetes": int(cm[1].sum())},
      "labels":    ["Sano","Diabetes"]
  },
  # roc_curve / precision_recall_curve devuelven thresholds con 1 elemento menos que los ejes;
  # alineamos agregando el umbral extremo en cada caso.
  "roc_points": [{"threshold": float(t), "fpr": float(f), "tpr": float(p)}
                 for t, f, p in zip(np.r_[1.0, t_roc], fpr, tpr)],
  "pr_points":  [{"threshold": float(t), "precision": float(p), "recall": float(r)}
                 for t, p, r in zip(np.r_[t_pr, 1.0], prec, rec)],
  "auc": {"roc": float(roc_auc_score(y_test, proba)),
          "pr":  float(average_precision_score(y_test, proba))},
  "presets": {
      "sano":       {"Embarazos":1,"Glucosa":85, "PresionArterial":66,"GrosorPiel":15,"Insulina":50, "IMC":22.0,"FuncionPedigri":0.20,"Edad":25},
      "diabetes":   {"Embarazos":9,"Glucosa":190,"PresionArterial":90,"GrosorPiel":40,"Insulina":300,"IMC":42.0,"FuncionPedigri":1.50,"Edad":55},
      "borderline": {"Embarazos":4,"Glucosa":140,"PresionArterial":72,"GrosorPiel":25,"Insulina":120,"IMC":33.0,"FuncionPedigri":0.60,"Edad":40},
  }
}

with open("model.json", "w", encoding="utf-8") as f:
    json.dump(model, f, indent=2, ensure_ascii=False)
```

Descargá el `model.json` resultante y reemplazá el del repo.

> **Opcional (solo si querés que el doble-click `file://` también use los pesos reales):**
> abrí `index.html`, buscá el bloque `<script id="embedded-model">` y reemplazá el objeto
> asignado a `EMBEDDED_MODEL` por el contenido de tu nuevo `model.json`. Si vas a usar GitHub
> Pages o un servidor local, **no hace falta**: ahí se carga `model.json` por `fetch`.

## Cómo funciona el *forward pass* (en `index.html`)

1. **Estandarizado:** `z = (x − scaler_mean) / scaler_scale`.
2. **Por capa:** `a = ReLU(a · W + b)`; en la **última** capa no se aplica ReLU.
3. **Softmax** sobre los 2 logits → `[p_sano, p_diabetes]`.
4. **Decisión:** `p_diabetes ≥ umbral` ⇒ *En riesgo*; si no, *Sano*. El umbral es ajustable
   (slider), no fijo en 0.50: ahí se ve el compromiso entre **falsos negativos** y **falsos
   positivos**.
