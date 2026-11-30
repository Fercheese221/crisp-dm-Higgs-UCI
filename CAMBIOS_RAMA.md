# Rama `revision-fase3-4`: cambios respecto a `main`

Revisión de los notebooks 02 y 03 y de `src/higgs.py`. Nada de esto toca los datos ni a `main`.

## `src/higgs.py`
- `ESPACIOS` (modelos, preprocesamiento y rejillas) vive aquí y es la **única** fuente de verdad. Se eliminó `_modelos_base()`; el 03 ya no define su propia copia.
- `modelo_final` clona el estimador base (antes reutilizaba el mismo objeto de `ESPACIOS` entre llamadas) y acepta `semilla=`.
- `crear_pipeline` y `preprocesador` usan `log_colas=False` por defecto (antes `True`, y la celda "base" del 02 mostraba el pipeline con logaritmo).
- `cargar_prueba`: el docstring documenta qué se consultó del archivo de prueba (solo duplicados) y que quedan 499 398 filas.
- Nuevas: `hash_filas`, `gemelos_en_comun`, `pipeline_base`, `guardar_mejores_parametros`.
- MLP con `log_colas=False`: la prueba de la sección 6 del 02 (3 semillas, datos de entrenamiento) no mostró mejora consistente con el logaritmo.
- Rejillas ampliadas: `C` en [0.001, 100], RF `min_samples_leaf` desde 3, HistGB con lr 0.03, 255 hojas, hoja mínima 300 y L2 10 (24 combinaciones en vez de 8), MLP con `alpha` 1e-2 y arquitectura (256, 128).

## `notebooks/02_preparacion.ipynb`
- Documenta el uso del conjunto de prueba y el aviso sobre duplicados en el archivo completo (extrapolación, por verificar).
- Sección 6: la decisión sobre `log1p` ya no usa la validación. Logística con validación cruzada en `X_tr`; MLP con 100 000 filas de `X_tr` y evaluación en el resto de `X_tr`, con 3 semillas y regla de decisión explícita.
- Textos ajustados: "los extremos no parecen errores", asimetría de `m_lv`, pipeline mostrado correctamente.

## `notebooks/03_modelado.ipynb`
- Sin la celda de "reconstruir estado" al inicio (ahora es un apéndice con `REANUDAR = False`). Corre completo con *Run All*.
- Comprobación de `scikit-learn >= 1.6` con mensaje claro.
- Búsqueda: `n_iter` por modelo, aviso cuando el óptimo cae en el borde de la rejilla, y `resultados/busqueda_detalle.csv` con todas las combinaciones.
- Nuevo `Voting3` (sin la logística) como control del voto suave.
- Nueva sección 7: intervalos bootstrap del AUC y diferencias pareadas.
- Nueva sección 8: el MLP con 3 semillas.
- Conclusiones: cifras de Baldi et al. (Tabla I) y aclaración de que los hiperparámetros se eligen con validación cruzada.

## `scripts/duplicados_hash.py`
Una pasada por `HIGGS.csv` que mide las repeticiones reales, las etiquetas contradictorias y cuántas filas del conjunto de prueba tienen copia en el resto del archivo.

## Estado
Notebooks 02 y 03 ejecutados y con los textos actualizados. Resultados en `resultados/`.
Decisiones tomadas con la corrida: `log1p` descartado para todos los modelos (sección 6 del 02), `Voting3` incluido como control, y el stacking supera a las tres semillas del MLP.

## Pendiente
- Correr `scripts/duplicados_hash.py` sobre el `HIGGS.csv` completo y reportar el resultado.
- Varios óptimos del Gradient Boosting y de la red siguen en el borde de su rejilla: se puede ampliar la búsqueda si se quiere afinar.
- Fase 5 (evaluación con el conjunto de prueba) con los mismos modelos.

## Cambios de repo que no están en estos archivos
- `requirements.txt`: `scikit-learn>=1.6`.
- `.gitignore`: añadir `modelos/` (y **no** `resultados/`, porque `higgs.py` lee `resultados/mejores_parametros.json`).
- README: los modelos se regeneran con el 03 (~30 min) o con `modelo_final`.