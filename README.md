# Buscando la aguja en el pajar del LHC
Proyecto de minería de datos con CRISP-DM sobre el dataset HIGGS (UCI).

## Pregunta
¿Se pueden distinguir eventos con bosón de Higgs de eventos de fondo
usando solo las variables de bajo nivel, y cuánto aportan las de alto nivel?

## Cómo reproducir
1. Instalar dependencias: `pip install -r requirements.txt`
2. Descargar `HIGGS.csv.gz` de https://archive.ics.uci.edu/dataset/280/higgs
   y descomprimirlo (no está en el repo por su tamaño).
3. Abrir notebooks/00_muestreo.ipynb, poner en RUTA_CSV la ruta al archivo
   descargado y ejecutar todas las celdas. Genera data/higgs_sample.parquet
   y data/higgs_test.parquet (semilla 42, así todos obtienen los mismos archivos).
4. Ejecutar en orden `01_eda`, `02_preparacion` y `03_modelado`. El último tarda
   cerca de una hora y guarda los modelos en `modelos/`.

## Estructura
- `data/`: parquet locales (ignorados por Git)
- `notebooks/`: análisis por fase de CRISP-DM
  - `00_muestreo`: genera la muestra de trabajo y el conjunto de prueba
  - `01_eda`: fase 2, comprensión de los datos
  - `02_preparacion`: fase 3, duplicados, conjuntos A y B, partición y Pipeline
  - `03_modelado`: fase 4, curva de aprendizaje, ajuste y ensambles
- `src/higgs.py`: funciones compartidas (variables, partición y preprocesamiento)
- `resultados/`: tablas de resultados (AUC, hiperparámetros, curva de aprendizaje)
- `modelos/`: modelos entrenados en formato joblib (ignorados por Git)

## Datos
Whiteson, D. (2014). HIGGS. UCI Machine Learning Repository.
https://doi.org/10.24432/C5V312 (CC BY 4.0)