"""Mide cuántas filas repetidas hay en el HIGGS.csv completo.

Una sola pasada por bloques (cabe en 8 GB de RAM): calcula una huella (hash) de
las 28 variables de cada fila y la guarda junto con la etiqueta. Al final
resume cuántas filas están repetidas, de qué clase son, si hay etiquetas
contradictorias y cuántas filas del conjunto de prueba (últimas 500 000) tienen
una copia exacta en el resto del archivo.

Uso (desde la raíz del repo, en PowerShell):
    python scripts/duplicados_hash.py "C:\\ruta\\a\\HIGGS.csv"
Escribe resultados/duplicados_archivo_completo.json. No modifica ningún dato.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_PRUEBA = 500_000
TAM_BLOQUE = 500_000


def main(ruta_csv, salida):
    hashes, etiquetas = [], []
    for k, bloque in enumerate(pd.read_csv(ruta_csv, header=None, dtype=np.float32,
                                           chunksize=TAM_BLOQUE)):
        hashes.append(pd.util.hash_pandas_object(bloque.iloc[:, 1:], index=False).to_numpy())
        etiquetas.append(bloque.iloc[:, 0].to_numpy().astype(np.uint8))
        print(f"bloque {k + 1}: {sum(len(h) for h in hashes):,} filas", flush=True)
    h = np.concatenate(hashes)
    y = np.concatenate(etiquetas)
    n = len(h)

    _, inicio, cuentas = np.unique(h, return_index=True, return_counts=True)
    n_unicas = len(cuentas)
    repetidas = n - n_unicas                      # copias sobrantes (se conserva una por grupo)

    # filas que son copia de una fila anterior del archivo
    es_copia = np.ones(n, dtype=bool)
    es_copia[inicio] = False

    # etiquetas contradictorias: mismo hash con las dos clases
    contradictorias = int(len(np.intersect1d(np.unique(h[y == 0]), np.unique(h[y == 1]))))

    # prueba (últimas 500 000 filas) contra el resto
    h_pool, h_test = h[:n - N_PRUEBA], h[n - N_PRUEBA:]
    dentro_test = N_PRUEBA - len(np.unique(h_test))
    test_con_gemelo_en_pool = int(np.isin(h_test, h_pool).sum())

    res = {
        "filas": int(n),
        "filas_unicas": int(n_unicas),
        "filas_repetidas": int(repetidas),
        "porcentaje_repetidas": round(100 * repetidas / n, 3),
        "repetidas_de_senal": int((es_copia & (y == 1)).sum()),
        "repetidas_de_fondo": int((es_copia & (y == 0)).sum()),
        "grupos_con_etiquetas_contradictorias": contradictorias,
        "prueba_repetidas_dentro_de_si": int(dentro_test),
        "prueba_filas_con_copia_en_el_resto_del_archivo": test_con_gemelo_en_pool,
    }
    Path(salida).parent.mkdir(exist_ok=True)
    with open(salida, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python scripts/duplicados_hash.py ruta/a/HIGGS.csv")
    main(sys.argv[1], Path(__file__).resolve().parents[1] / "resultados" / "duplicados_archivo_completo.json")
