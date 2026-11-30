"""Funciones compartidas por los notebooks de preparación, modelado y evaluación.

Tenerlas en un solo lugar garantiza que todas las fases usen exactamente
los mismos conjuntos de variables, la misma partición, el mismo
preprocesamiento y la misma definición de cada modelo.

Requiere scikit-learn >= 1.6 (el notebook de modelado usa FrozenEstimator).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEMILLA = 42
RAIZ = Path(__file__).resolve().parents[1]
RUTA_MUESTRA = RAIZ / "data" / "higgs_sample.parquet"
RUTA_PRUEBA = RAIZ / "data" / "higgs_test.parquet"
RUTA_PARAMETROS = RAIZ / "resultados" / "mejores_parametros.json"

# 21 variables de bajo nivel (lo que mide el detector)
BAJO = (
    ["lepton_pt", "lepton_eta", "lepton_phi",
     "missing_energy_magnitude", "missing_energy_phi"]
    + [f"jet{j}_{v}" for j in range(1, 5) for v in ("pt", "eta", "phi", "btag")]
)
# 7 variables de alto nivel (masas invariantes calculadas por físicos)
ALTO = ["m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb"]

# Los dos conjuntos de la pregunta central
CONJUNTOS = {"A": BAJO, "B": BAJO + ALTO}

# Variables con cola larga a la derecha (momentos, energía faltante y masas)
CON_COLA = [c for c in BAJO + ALTO
            if c.endswith("_pt") or c == "missing_energy_magnitude" or c.startswith("m_")]


# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
def cargar_muestra(quitar_duplicados=True):
    """Lee la muestra de trabajo (entrenamiento + validación).

    Por defecto elimina filas repetidas. Es una operación que no usa la
    etiqueta ni aprende parámetros, por lo que se puede hacer antes de partir.
    """
    df = pd.read_parquet(RUTA_MUESTRA)
    if quitar_duplicados:
        df = df.drop_duplicates(ignore_index=True)
    return df


def cargar_prueba(quitar_duplicados=True):
    """Conjunto de prueba. Solo se usa en la fase 5, una única vez.

    Las decisiones de modelado (variables, preprocesamiento, hiperparámetros,
    elección de modelos) no dependen de este archivo. Lo único que se consultó
    antes de la fase 5 fue un control de calidad: contar filas repetidas
    (602 de 500 000) y comprobar que no tuvieran etiquetas contradictorias.

    Igual que cargar_muestra, elimina por defecto esas filas repetidas, de modo
    que ambas partes se traten igual. Con el valor por defecto el conjunto de
    prueba queda con 499 398 filas. Para comparar con cifras publicadas sobre
    las 500 000 filas originales, usar quitar_duplicados=False.
    """
    df = pd.read_parquet(RUTA_PRUEBA)
    if quitar_duplicados:
        df = df.drop_duplicates(ignore_index=True)
    return df


def dividir(df, prop_validacion=0.2, semilla=SEMILLA):
    """Partición estratificada en entrenamiento y validación con semilla fija."""
    X = df[BAJO + ALTO]
    y = df["label"]
    return train_test_split(X, y, test_size=prop_validacion,
                            random_state=semilla, stratify=y)


def hash_filas(X):
    """Huella de cada fila sobre las 28 variables (sin la etiqueta ni el índice)."""
    return pd.util.hash_pandas_object(X[BAJO + ALTO], index=False)


def gemelos_en_comun(X_a, X_b):
    """Cuántas filas de X_b tienen una copia exacta (mismas 28 variables) en X_a.

    Sirve para vigilar que un mismo evento no esté en entrenamiento y en
    validación o prueba. No usa etiquetas.
    """
    return int(hash_filas(X_b).isin(set(hash_filas(X_a))).sum())


# --------------------------------------------------------------------------
# Preprocesamiento y pipelines
# --------------------------------------------------------------------------
def preprocesador(columnas, log_colas=False):
    """Transformación para modelos sensibles a la escala (logística y MLP).

    Estandariza las variables y, si log_colas=True, aplica antes log(1 + x) a
    las de cola larga. Las columnas que no están en `columnas` se descartan, de
    modo que el mismo X sirve para el conjunto A y el B.
    """
    con_cola = [c for c in columnas if c in CON_COLA] if log_colas else []
    resto = [c for c in columnas if c not in con_cola]
    pasos = [("resto", StandardScaler(), resto)]
    if con_cola:
        pasos.append(("colas", make_pipeline(FunctionTransformer(np.log1p),
                                             StandardScaler()), con_cola))
    return ColumnTransformer(pasos, remainder="drop")


def seleccionar(columnas):
    """Solo elige columnas, sin transformar. Es lo que necesitan los árboles."""
    return ColumnTransformer([("sel", "passthrough", columnas)], remainder="drop")


def crear_pipeline(modelo, columnas, escalar, log_colas=False):
    """Une selección de variables, preprocesamiento y modelo en un Pipeline.

    escalar=False es para árboles. Con escalar=True se estandariza y, solo si
    log_colas=True, se aplica además log(1 + x) a las variables de cola larga.
    """
    prep = preprocesador(columnas, log_colas) if escalar else seleccionar(columnas)
    return Pipeline([("prep", prep), ("modelo", modelo)])


# --------------------------------------------------------------------------
# Modelos: única definición de cada algoritmo y de su espacio de búsqueda
# --------------------------------------------------------------------------
# `modelo`: estimador base. `prep`: cómo se preprocesa. `params`: rejilla que
# explora la búsqueda aleatoria. `n_iter`: combinaciones que se prueban como
# máximo. `n_jobs`: paralelismo de la búsqueda (los bosques ya paralelizan por
# dentro, así que la búsqueda va en serie).
ESPACIOS = {
    "LogReg": dict(
        modelo=LogisticRegression(max_iter=2000),
        prep=dict(escalar=True, log_colas=False), n_jobs=-1, n_iter=6,
        params={"modelo__C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "RandomForest": dict(
        modelo=RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEMILLA),
        prep=dict(escalar=False), n_jobs=1, n_iter=12,
        params={"modelo__max_features": ["sqrt", 0.33, 0.5],
                "modelo__min_samples_leaf": [3, 10, 30, 100]}),
    "HistGB": dict(
        modelo=HistGradientBoostingClassifier(max_iter=1000, early_stopping=True,
                                              random_state=SEMILLA),
        prep=dict(escalar=False), n_jobs=1, n_iter=24,
        params={"modelo__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "modelo__max_leaf_nodes": [31, 63, 127, 255],
                "modelo__min_samples_leaf": [20, 100, 300],
                "modelo__l2_regularization": [0.0, 1.0, 10.0]}),
    "MLP": dict(
        modelo=MLPClassifier(batch_size=256, early_stopping=True, max_iter=200,
                             random_state=SEMILLA),
        prep=dict(escalar=True, log_colas=False), n_jobs=-1, n_iter=8,
        params={"modelo__hidden_layer_sizes": [(64, 64), (128, 64), (128, 128, 64), (256, 128)],
                "modelo__alpha": [1e-4, 1e-3, 1e-2]}),
}

NOMBRES_BASE = list(ESPACIOS)
ARBOLES_FINAL_RF = 200   # en la búsqueda se usan 100 para ahorrar tiempo


def cargar_mejores_parametros():
    """Lee resultados/mejores_parametros.json -> {(modelo, conjunto): {param: valor}}."""
    with open(RUTA_PARAMETROS) as f:
        crudo = json.load(f)
    mejores = {}
    for clave, params in crudo.items():
        modelo, conj = clave.rsplit("_", 1)
        mejores[(modelo, conj)] = {k: tuple(v) if isinstance(v, list) else v
                                   for k, v in params.items()}
    return mejores


def guardar_mejores_parametros(mejores):
    """Escribe {(modelo, conjunto): params} en resultados/mejores_parametros.json."""
    RUTA_PARAMETROS.parent.mkdir(exist_ok=True)
    with open(RUTA_PARAMETROS, "w") as f:
        json.dump({f"{m}_{c}": {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in p.items()}
                   for (m, c), p in mejores.items()}, f, indent=2)


def pipeline_base(nombre, conj):
    """Pipeline sin entrenar y con los parámetros por defecto de ESPACIOS."""
    esp = ESPACIOS[nombre]
    return crear_pipeline(clone(esp["modelo"]), CONJUNTOS[conj], **esp["prep"])


def modelo_final(nombre, conj, mejores=None, semilla=None):
    """Pipeline sin entrenar con los mejores hiperparámetros de (modelo, conjunto).

    `mejores` es el diccionario de la búsqueda; si no se da, se lee del JSON.
    Siempre se clona el estimador base, de modo que cada llamada devuelve un
    objeto nuevo e independiente. `semilla` permite repetir el entrenamiento
    con otra semilla (solo para los modelos que tienen random_state).
    """
    mejores = mejores if mejores is not None else cargar_mejores_parametros()
    pipe = pipeline_base(nombre, conj)
    pipe.set_params(**mejores[(nombre, conj)])
    if nombre == "RandomForest":
        pipe.set_params(modelo__n_estimators=ARBOLES_FINAL_RF)
    if semilla is not None and "random_state" in pipe.named_steps["modelo"].get_params():
        pipe.set_params(modelo__random_state=semilla)
    return pipe
