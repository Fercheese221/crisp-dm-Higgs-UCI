# Buscando la aguja en el pajar del LHC
Proyecto de minería de datos con CRISP-DM sobre el dataset HIGGS (UCI).

## Pregunta
¿Se pueden distinguir eventos con bosón de Higgs de eventos de fondo
usando solo las variables de bajo nivel, y cuánto aportan las de alto nivel?

## Cómo reproducir
1. Instalar dependencias: `pip install -r requirements.txt`
   (se necesita `scikit-learn >= 1.6`).
2. Descargar `HIGGS.csv.gz` de https://archive.ics.uci.edu/dataset/280/higgs
   y descomprimirlo (no está en el repo por su tamaño).
3. Abrir notebooks/00_muestreo.ipynb, poner en RUTA_CSV la ruta al archivo
   descargado y ejecutar todas las celdas. Genera data/higgs_sample.parquet
   y data/higgs_test.parquet (semilla 42, así todos obtienen los mismos archivos).
4. Ejecutar los notebooks en orden: 01_eda, 02_preparacion, 03_modelado,
   04_evaluacion y 05_conclusiones.
   El 03 tarda alrededor de una hora en una computadora de 16 núcleos (casi la
   mitad es el stacking) y unos 10 minutos más si se dejan activadas las
   semillas extra del MLP (`CORRER_SEMILLAS_MLP`). Guarda los modelos en
   `modelos/` y las tablas en `resultados/`. El 04 evalúa una sola vez en el
   conjunto de prueba y guarda las probabilidades en `resultados/probas_prueba.npz`.

## Estructura
- `data/`: parquet locales (ignorados por Git)
- `notebooks/`: análisis por fase de CRISP-DM
- `src/`: código reutilizable (`higgs.py` define variables, pipelines, modelos y rejillas de búsqueda)
- `resultados/`: tablas y parámetros que generan los notebooks. Sí se versionan,
  porque `src/higgs.py` lee `resultados/mejores_parametros.json`
- `modelos/`: modelos entrenados (`.joblib`). **No se suben a Git.** Se regeneran
  ejecutando el notebook 03 o con `modelo_final(...)` de `src/higgs.py`
- `scripts/`: utilidades que se corren aparte, como `duplicados_hash.py`, que mide
  las filas repetidas en el `HIGGS.csv` completo

## Datos
Whiteson, D. (2014). HIGGS. UCI Machine Learning Repository.
https://doi.org/10.24432/C5V312 (CC BY 4.0)

## Autores
Leonardo de Jesús Esquivel Palacios, Fernando Tapia Martínez y Ángel Noel Pérez Martínez.