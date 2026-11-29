"""Funciones compartidas por los notebooks de preparación, modelado y evaluación.

Tenerlas en un solo lugar garantiza que todas las fases usen exactamente
los mismos conjuntos de variables, la misma partición y el mismo
preprocesamiento.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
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


def cargar_muestra(quitar_duplicados=True):
    """Lee la muestra de trabajo. Por defecto elimina filas repetidas."""
    df = pd.read_parquet(RUTA_MUESTRA)
    if quitar_duplicados:
        df = df.drop_duplicates(ignore_index=True)
    return df


def cargar_prueba(quitar_duplicados=True):
    """Conjunto de prueba. Solo se usa en la fase 5, una única vez.

    Igual que cargar_muestra, elimina por defecto las filas repetidas (602 de
    500 000; ninguna con etiquetas contradictorias).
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


def preprocesador(columnas, log_colas=True):
    """Transformación para modelos sensibles a la escala (logística y MLP).

    Aplica log(1 + x) a las variables con cola larga y después estandariza
    todas. Las columnas que no están en `columnas` se descartan, de modo que el
    mismo X sirve para el conjunto A y el B.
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


def crear_pipeline(modelo, columnas, escalar, log_colas=True):
    """Une selección de variables, preprocesamiento y modelo en un Pipeline.

    escalar=False es para árboles. Con escalar=True, log_colas decide si
    además se aplica log(1 + x) a las variables de cola larga.
    """
    prep = preprocesador(columnas, log_colas) if escalar else seleccionar(columnas)
    return Pipeline([("prep", prep), ("modelo", modelo)])


# Modelo base y preprocesamiento de cada algoritmo. Deben coincidir con
# ESPACIOS de notebooks/03_modelado.ipynb (que además define el espacio de búsqueda).
def _modelos_base():
    return {
        "LogReg": (LogisticRegression(max_iter=2000), dict(escalar=True, log_colas=False)),
        "RandomForest": (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEMILLA),
                         dict(escalar=False)),
        "HistGB": (HistGradientBoostingClassifier(max_iter=1000, early_stopping=True,
                                                  random_state=SEMILLA),
                   dict(escalar=False)),
        "MLP": (MLPClassifier(batch_size=256, early_stopping=True, max_iter=200,
                              random_state=SEMILLA),
                dict(escalar=True, log_colas=True)),
    }


NOMBRES_BASE = ["LogReg", "RandomForest", "HistGB", "MLP"]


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


def modelo_final(nombre, conj, mejores=None):
    """Pipeline sin entrenar con los mejores hiperparámetros de (modelo, conjunto).

    Igual que modelo_final de 03_modelado, pero lee los parámetros del JSON en
    lugar de repetir la búsqueda. RandomForest usa 200 árboles en el modelo final.
    """
    mejores = mejores or cargar_mejores_parametros()
    modelo, prep = _modelos_base()[nombre]
    pipe = crear_pipeline(modelo, CONJUNTOS[conj], **prep)
    pipe.set_params(**mejores[(nombre, conj)])
    if nombre == "RandomForest":
        pipe.set_params(modelo__n_estimators=200)
    return pipe
