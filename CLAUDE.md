# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proyecto

Proyecto de minería de datos (CRISP-DM) sobre el dataset HIGGS de UCI. Pregunta central: ¿se distingue señal (Higgs) de fondo usando solo las 21 variables de bajo nivel (conjunto **A**), y cuánto aportan las 7 de alto nivel (conjunto **B** = A + alto nivel)? Texto y comentarios están en español; mantenlo así.

El repo git está en `crisp-dm-Higgs-UCI/` (el directorio padre `proyecto_mineria/` tiene su propio `.git` y lo ve como no versionado).

## Comandos

No hay build, lint ni tests. Todo se ejecuta desde Jupyter:

```bash
pip install -r requirements.txt     # versiones fijadas (Python 3.14); sklearn y joblib deben coincidir para cargar los .joblib
jupyter notebook                    # abrir notebooks/ y ejecutar en orden
```

Los datos no están en el repo. Hay que bajar `HIGGS.csv.gz` de UCI, descomprimirlo, poner la ruta en `RUTA_CSV` de `notebooks/00_muestreo.ipynb` y ejecutarlo: genera `data/higgs_sample.parquet` (500k filas) y `data/higgs_test.parquet` (últimas 500k filas, prueba oficial), con semilla 42.

## Arquitectura

Un notebook por fase CRISP-DM, ejecutados en orden, que comparten la lógica a través de `src/higgs.py`:

- `00_muestreo` → `01_eda` → `02_preparacion` → `03_modelado`. (La fase 5, evaluación, aún no existe.)
- Los notebooks 02+ hacen `sys.path.insert(0, "..")` e importan `from src.higgs import ...`; deben ejecutarse con `notebooks/` como directorio actual (las rutas `../data`, `../resultados` y `../modelos` son relativas).
- `src/higgs.py` es la única fuente de verdad de: listas de columnas (`BAJO`, `ALTO`, `CONJUNTOS`, `CON_COLA`), partición estratificada 80/20 con `SEMILLA = 42` (`dividir`) y construcción de pipelines (`crear_pipeline`). Cambios aquí afectan a todas las fases; no dupliques estas definiciones en los notebooks (el EDA es la excepción: deriva `BAJO`/`ALTO` de los nombres de columna).
- `crear_pipeline(modelo, columnas, escalar, log_colas)`: siempre recibe el `X` completo (28 columnas) y selecciona internamente el conjunto A o B. `escalar=True` (LogReg, MLP) aplica `log1p` opcional a las variables de cola larga + `StandardScaler`; `escalar=False` (RandomForest, HistGB) solo selecciona columnas. Los hiperparámetros se prefijan `modelo__` en búsquedas y en `mejores_parametros.json`.

## Reglas de datos importantes

- `cargar_muestra()` elimina duplicados por defecto (`quitar_duplicados=True`); el EDA y la fase 2 documentan por qué. Usa `quitar_duplicados=False` solo para comparar.
- `cargar_prueba()` (conjunto de prueba) elimina duplicados por defecto, igual que `cargar_muestra()`, y debe usarse **una única vez**, en la fase 5. No lo uses para ajustar ni comparar modelos; la selección va sobre validación.
- `data/*`, `*.parquet` y `modelos/` están en `.gitignore`; los modelos entrenados (`modelos/{Modelo}_{A|B}.joblib`) se regeneran ejecutando `03_modelado`. Lo que sí se versiona de esa fase es `resultados/mejores_parametros.json`; el notebook también escribe/lee `resultados/validacion_modelos.csv`, que hoy no está en el repo.
- `03_modelado` guarda cada modelo base con joblib y reconstruye el `VotingClassifier` envolviéndolos en `FrozenEstimator` (sin reentrenar); el ensamble no se guarda en disco.

## Reglas de ciencia de datos

- **No modificar `data/raw`.** Los datos originales son de solo lectura; cualquier limpieza o transformación se escribe en otro archivo. (Hoy el repo no tiene `data/raw/`: el CSV original queda fuera y `data/` contiene solo los parquet generados por `00_muestreo`. Si se crea `data/raw/`, aplica esta regla.)
- **Usar siempre `random_state=42`** (`SEMILLA` en `src/higgs.py`) en particiones, modelos, búsquedas y muestreos, para que los resultados sean reproducibles.
- **Separar train/test antes de transformar.** Todo preprocesamiento (escalado, `log1p`, selección de variables) se ajusta solo con entrenamiento, dentro de un `Pipeline`, para evitar fuga de datos. Nunca ajustes transformaciones sobre el dataset completo.
- **Entrenamientos pesados van a Colab**, no a la máquina local: búsquedas de hiperparámetros extensas, RandomForest/HistGB/MLP sobre todo el entrenamiento y cualquier cosa que tarde mucho. Local queda para EDA, preparación y pruebas pequeñas.
