"""Funciones compartidas por los notebooks de preparación, modelado y evaluación.

Tenerlas en un solo lugar garantiza que todas las fases usen exactamente
los mismos conjuntos de variables, la misma partición y el mismo
preprocesamiento.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEMILLA = 42
RAIZ = Path(__file__).resolve().parents[1]
RUTA_MUESTRA = RAIZ / "data" / "higgs_sample.parquet"
RUTA_PRUEBA = RAIZ / "data" / "higgs_test.parquet"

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


def cargar_prueba():
    """Conjunto de prueba. Solo se usa en la fase 5, una única vez."""
    return pd.read_parquet(RUTA_PRUEBA)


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
