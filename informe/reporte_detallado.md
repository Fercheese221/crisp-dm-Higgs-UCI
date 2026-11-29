# Reporte técnico detallado: clasificación de eventos con bosón de Higgs (HIGGS, UCI)

*Leonardo de Jesús Esquivel Palacios, Fernando Tapia Martínez y Ángel Noel Pérez Martínez*

Este reporte documenta, fase por fase, todo lo que se hizo en el proyecto, las decisiones tomadas y por qué, y los resultados completos. El resumen en formato de artículo está en `articulo.md`; aquí se incluyen los detalles que allá se omiten (hiperparámetros, tablas completas, tiempos, reproducibilidad y problemas encontrados).

**Pregunta central.** ¿Se pueden distinguir eventos con bosón de Higgs de eventos de fondo usando solo las variables de bajo nivel, y cuánto aportan las de alto nivel?

**Metodología.** CRISP-DM, un notebook por fase:

| Fase CRISP-DM | Notebook | Entrega |
|---|---|---|
| Muestreo | `00_muestreo` | `data/higgs_sample.parquet`, `data/higgs_test.parquet` |
| 2. Comprensión de los datos | `01_eda` | Hallazgos del EDA |
| 3. Preparación | `02_preparacion` | Funciones y pipeline en `src/higgs.py` |
| 4. Modelado | `03_modelado` | Modelos, `resultados/mejores_parametros.json`, `validacion_modelos.csv`, `curva_aprendizaje.csv` |
| 5. Evaluación | `04_evaluacion` | `resultados/prueba_modelos.csv` |
| 6. Conclusiones | `05_conclusiones` | `resultados/importancia_variables.csv`, conclusiones |

---

## 1. Comprensión del problema

El dataset HIGGS (Whiteson, 2014, UCI, CC BY 4.0) contiene 11 000 000 de eventos simulados de colisión, cada uno con una etiqueta: 1 si el evento contiene la señal de interés (producción de un bosón de Higgs) y 0 si es un proceso de fondo con estado final similar. Hay 28 variables por evento.

**Objetivo.** Clasificar cada evento como señal o fondo y cuantificar cuánto depende ese resultado de las variables de alto nivel.

**Diseño experimental.** Para responder se entrena la misma batería de modelos en dos escenarios:

- **Conjunto A:** 21 variables de bajo nivel.
- **Conjunto B:** A más las 7 de alto nivel (28 variables).

La diferencia de desempeño entre B y A, modelo por modelo, mide cuánto aportan las variables de alto nivel y qué tanto de esa información logra reconstruir cada algoritmo por su cuenta.

**Métrica.** AUC (área bajo la curva ROC) como métrica principal, porque no depende del umbral y las clases están casi balanceadas; exactitud con umbral 0.5 como métrica secundaria.

## 2. Comprensión de los datos

### 2.1. Obtención y muestreo

El archivo original (`HIGGS.csv.gz`, 2.8 GB comprimido, 11 000 000 filas y 29 columnas, es decir, etiqueta más 28 variables) no está en el repositorio. `00_muestreo` lo lee por bloques de 500 000 filas para controlar la memoria y genera, con semilla 42:

- **Muestra de trabajo:** 500 000 filas elegidas al azar entre las primeras 10 500 000, con índices exactos y reproducibles (53.1 % de señal).
- **Conjunto de prueba:** las últimas 500 000 filas del archivo (52.9 % de señal). Al cargarlo se eliminan 602 filas repetidas (ninguna con etiquetas contradictorias), igual que en la muestra, y quedan **499 398 eventos** (53.0 % de señal).

Las columnas se guardan en `float32` y la etiqueta en `int8`. En la ejecución de verificación el muestreo tardó 86 segundos.

### 2.2. Variables

**Bajo nivel (21):** `lepton_pt`, `lepton_eta`, `lepton_phi`, `missing_energy_magnitude`, `missing_energy_phi`, y para cada uno de los cuatro jets: `jetN_pt`, `jetN_eta`, `jetN_phi`, `jetN_btag`.

**Alto nivel (7):** `m_jj`, `m_jjj`, `m_lv`, `m_jlv`, `m_bb`, `m_wbb`, `m_wwbb`.

Glosario mínimo: un *jet* es el chorro de partículas que deja un quark o gluón; el *leptón* es un electrón o muón; la *energía faltante* es la que se lleva partículas que el detector no ve; el *b-tag* indica qué tan probable es que un jet venga de un quark *b*; `pt` es el momento transverso, `eta` la cercanía al haz y `phi` el ángulo alrededor de él; las masas invariantes combinan varias partículas para estimar la masa de una partícula madre.

### 2.3. Hallazgos del EDA (muestra de 500 000)

| Aspecto | Hallazgo |
|---|---|
| Calidad | Sin nulos. 534 filas duplicadas (0.1 %), todas de fondo; 533 grupos de repetidas, ninguno con etiquetas contradictorias |
| Balance | 53.1 % señal, 46.9 % fondo |
| Escala | Variables ya normalizadas: media ≈ 1 en `pt` y masas, media 0 y desviación ≈ 1 en `eta` y `phi` |
| b-tag | Tres niveles discretos por jet; proporciones casi iguales entre clases |
| Ángulos | Los `phi` son uniformes y casi idénticos en ambas clases |
| Colas | `pt` y masas con asimetría positiva fuerte (`m_jj` 6.6, `m_jjj` 5.0, `m_lv` 4.6); extremos físicos, no errores |

**Poder de separación de cada variable por sí sola** (AUC univariado; en la columna «árbol» se usa un árbol pequeño, que captura formas no monótonas):

| Variable | AUC monótono | AUC con árbol |
|---|---|---|
| `m_bb` | 0.557 | 0.670 |
| `m_wwbb` | 0.575 | 0.612 |
| `m_wbb` | 0.524 | 0.609 |
| `m_jjj` | 0.520 | 0.596 |
| `m_jlv` | 0.503 | 0.576 |
| `missing_energy_magnitude` | 0.543 | 0.547 |
| `jet1_pt` | 0.539 | 0.545 |
| `lepton_pt` | 0.508 | 0.543 |

Ninguna variable de bajo nivel supera 0.55 con árbol. Las variables de alto nivel más informativas son `m_bb`, `m_wwbb`, `m_wbb` y `m_jjj`; `m_jj` y `m_lv` casi no separan.

**Correlaciones.** Fuertes solo entre masas: `m_wbb`–`m_wwbb` 0.894, `m_jj`–`m_jjj` 0.796, `m_jjj`–`m_wbb` 0.610. Moderadas (< 0.5) entre masas y `pt` de los jets.

![Balance de clases](figuras/eda_balance.png)

![Variables de alto nivel, señal frente a fondo](figuras/eda_alto_nivel.png)

![Variables de bajo nivel continuas, señal frente a fondo](figuras/eda_bajo_nivel.png)

![Correlaciones entre variables](figuras/eda_correlaciones.png)

**Regla de trabajo derivada.** El EDA es exploratorio: toda decisión que use la etiqueta o ajuste algo con los datos (selección, escalado) se hace dentro de un `Pipeline` con validación cruzada, nunca sobre la muestra completa.

## 3. Preparación de los datos

Las funciones viven en `src/higgs.py`, de modo que todas las fases usan exactamente las mismas columnas, la misma partición y el mismo preprocesamiento.

| Decisión | Qué se hizo | Por qué |
|---|---|---|
| Duplicados | Se quitaron 534 filas (499 466 quedan; la proporción de señal pasa de 0.5307 a 0.5313) | Evita que una copia caiga en entrenamiento y su gemela en validación. No usa la etiqueta, así que no genera fuga |
| Conjuntos | A (21) y B (28) | Son las dos versiones de la pregunta central |
| Partición | 80 % entrenamiento (399 572) y 20 % validación (99 894), estratificada, semilla 42 | Comparar modelos sin tocar la prueba |
| Escalado | `StandardScaler` para regresión logística y MLP; nada para árboles | Los árboles solo comparan contra umbrales |
| Colas largas | Se conservan los extremos; $\log(1+x)$ solo en el MLP | Ver prueba abajo |
| Fugas | Selección, transformación y modelo dentro de un `Pipeline` | El escalador se ajusta solo con el entrenamiento de cada pliegue |

**Transformación logarítmica.** Reduce la asimetría de todas las variables de cola larga (por ejemplo `m_jj` de 6.61 a 2.57, `missing_energy_magnitude` de 1.50 a 0.40). Se probó su efecto sobre el AUC en validación:

| Modelo | Conjunto | Sin log | Con log |
|---|---|---|---|
| Regresión logística | A | 0.5940 | 0.5877 |
| Regresión logística | B | 0.6839 | 0.6786 |
| MLP pequeño (100 000 filas) | A | 0.7118 | 0.7153 |
| MLP pequeño (100 000 filas) | B | 0.8006 | 0.8010 |

La regresión logística empeora levemente (la información de las masas no es monótona: la señal se concentra alrededor de un pico), mientras que la red mejora levemente con A. Por eso `log_colas` es una opción del pipeline que se activa solo para el MLP.

**Comprobación del escalador.** Ajustado con entrenamiento, deja medias exactamente 0 y desviaciones 1 en entrenamiento; en validación quedan en 0.0004 y 1.0005, lo esperable para datos que no participaron en el ajuste.

![Efecto de la transformación logarítmica en `m_jj`](figuras/prep_log_mjj.png)

## 4. Modelado

### 4.1. Curva de aprendizaje

Se entrenaron regresión logística y HistGB con 10 000, 50 000, 100 000, 200 000 y 399 572 filas y se midió el AUC en validación:

| Filas | LogReg A | LogReg B | HistGB A | HistGB B |
|---|---|---|---|---|
| 10 000 | 0.5906 | 0.6819 | 0.6464 | 0.7795 |
| 50 000 | 0.5932 | 0.6830 | 0.6937 | 0.8048 |
| 100 000 | 0.5938 | 0.6834 | 0.7055 | 0.8110 |
| 200 000 | 0.5940 | 0.6841 | 0.7186 | 0.8172 |
| 399 572 | 0.5940 | 0.6839 | 0.7274 | 0.8215 |

La regresión logística se estanca desde las primeras 10 000 filas: su límite no son los datos sino que solo traza fronteras lineales. HistGB sigue mejorando; con B la subida entre 200 000 y 400 000 filas es de 0.004, pero con A sube cerca de 0.01 y no se aplana. Con 400 000 filas se pueden comparar modelos de forma justa, pero con el conjunto A los modelos flexibles probablemente ganarían con más datos. La propuesta original planteaba llegar a 1 millón de filas; la muestra de 500 000 (con 20 % reservado para validación) lo impide.

![Curva de aprendizaje](figuras/curva_aprendizaje.png)

### 4.2. Ajuste de hiperparámetros

`RandomizedSearchCV` con validación cruzada estratificada de 3 pliegues, métrica AUC, a lo sumo 8 combinaciones por modelo y una submuestra de 100 000 filas del entrenamiento (la curva de aprendizaje indica que con ese tamaño el orden entre configuraciones ya es estable). La búsqueda completa tardó unos 7 minutos. Espacios explorados:

| Modelo | Hiperparámetros explorados |
|---|---|
| Regresión logística | `C` ∈ {0.01, 0.1, 1, 10} |
| Random Forest | `max_features` ∈ {sqrt, 0.33, 0.5}; `min_samples_leaf` ∈ {10, 30, 100}; 100 árboles en la búsqueda |
| HistGB | `learning_rate` ∈ {0.05, 0.1, 0.2}; `max_leaf_nodes` ∈ {31, 63, 127}; `min_samples_leaf` ∈ {20, 100}; `l2_regularization` ∈ {0, 1}; parada temprana |
| MLP | capas ocultas ∈ {(64,64), (128,64), (128,128,64)}; `alpha` ∈ {1e-4, 1e-3}; parada temprana |

**Resultados de la búsqueda** (AUC medio de validación cruzada, submuestra de 100 000):

| Modelo | AUC_cv A | AUC_cv B | Minutos A / B |
|---|---|---|---|
| Regresión logística | 0.5956 | 0.6825 | 0.2 / 0.0 |
| Random Forest | 0.6933 | 0.8004 | 1.8 / 2.2 |
| HistGB | 0.7107 | 0.8096 | 0.5 / 0.4 |
| MLP | 0.7062 | 0.7926 | 0.8 / 0.6 |

**Hiperparámetros elegidos** (`resultados/mejores_parametros.json`):

| Modelo | Conjunto A | Conjunto B |
|---|---|---|
| Regresión logística | `C` = 0.01 | `C` = 10 |
| Random Forest | `min_samples_leaf` = 10, `max_features` = sqrt | `min_samples_leaf` = 10, `max_features` = 0.33 |
| HistGB | `learning_rate` = 0.05, `max_leaf_nodes` = 63, `min_samples_leaf` = 100, `l2_regularization` = 1.0 | igual que A |
| MLP | capas (128, 64), `alpha` = 0.001 | igual que A |

Observaciones: HistGB elige la misma configuración conservadora en los dos conjuntos (aprende despacio y se apoya en la parada temprana); en Random Forest siempre ganan las hojas de 10 eventos; la red de dos capas supera a la de tres con 100 000 filas; la regresión logística casi no cambia con `C`. El Random Forest final usa 200 árboles. Los AUC de la búsqueda son menores que los finales porque se calculan con solo 100 000 filas divididas en pliegues.

### 4.3. Entrenamiento final y ensambles

Cada modelo se reentrenó con las 399 572 filas de entrenamiento y se evaluó en validación:

| Modelo | Conj. | AUC | Exactitud | Min. de entrenamiento | Seg. de predicción (99 894 filas) |
|---|---|---|---|---|---|
| Regresión logística | A | 0.5940 | 0.5655 | 0.01 | 0.02 |
| Random Forest | A | 0.7161 | 0.6579 | 1.02 | 1.08 |
| HistGB | A | 0.7354 | 0.6727 | 0.43 | 1.53 |
| MLP | A | 0.7652 | 0.6984 | 2.97 | 0.08 |
| Voting | A | 0.7582 | 0.6931 | 4.42 | 2.87 |
| Stacking | A | 0.7680 | 0.7015 | 12.53 | 2.71 |
| Regresión logística | B | 0.6839 | 0.6407 | 0.01 | 0.03 |
| Random Forest | B | 0.8152 | 0.7339 | 1.81 | 1.05 |
| HistGB | B | 0.8250 | 0.7424 | 0.51 | 1.50 |
| MLP | B | 0.8314 | 0.7486 | 3.14 | 0.10 |
| Voting | B | 0.8299 | 0.7474 | 5.47 | 2.55 |
| Stacking | B | 0.8361 | 0.7524 | 13.51 | 2.41 |

El tiempo del Voting es la suma de sus cuatro modelos base; el del Stacking incluye la validación cruzada interna.

**Stacking.** Combina los cuatro modelos base con una regresión logística sobre sus probabilidades. Para que el modelo final no aprenda de predicciones sobre datos que los base ya vieron, scikit-learn genera las predicciones de entrenamiento con validación cruzada interna de 3 pliegues; por eso cada modelo base se entrena cuatro veces y es la estrategia más costosa. Los pesos aprendidos:

| Conjunto | Reg. logística | Random Forest | HistGB | MLP |
|---|---|---|---|---|
| A | −0.55 | 0.13 | 2.56 | 2.61 |
| B | −0.12 | 0.97 | 2.18 | 2.48 |

Casi todo el peso va a HistGB y a la red; la regresión logística recibe un peso negativo pequeño que corrige a los demás. La ganancia parece venir de mezclar dos formas distintas de aprender (árboles y red) y no de sumar modelos.

**Voting.** Se armó con los cuatro modelos base ya entrenados, envueltos en `FrozenEstimator` para que no se reentrenen, y promedia las probabilidades con el mismo peso (25 % cada uno). No mejora a la red sola, porque la regresión logística, mucho más débil, arrastra el promedio. Sirvió como control: el stacking gana gracias a que aprende los pesos.

![Comparación en validación (AUC)](figuras/validacion_auc.png)

![Curvas ROC en validación](figuras/validacion_roc.png)

![Costo contra beneficio en validación](figuras/validacion_costo.png)

## 5. Evaluación

### 5.1. Procedimiento

`04_evaluacion` carga los modelos de `modelos/` (o los reentrena con los parámetros del JSON si no existen), y antes de tocar la prueba comprueba que reproducen la validación de la fase 4. Después lee `higgs_test.parquet` una sola vez, guarda las probabilidades de cada modelo (`resultados/probas_prueba.npz`) y calcula las métricas. Ningún modelo se reajusta con datos de prueba. Los intervalos de confianza del AUC se calcularon con la aproximación de Hanley y McNeil (1982).

### 5.2. Reproducibilidad de la validación

Al reentrenar todo en una máquina distinta, la diferencia máxima de AUC de validación con la fase 4 fue de 0.0024:

| Modelo | Conj. | AUC reentrenado | AUC fase 4 | Diferencia |
|---|---|---|---|---|
| Regresión logística | A / B | 0.5940 / 0.6839 | 0.5940 / 0.6839 | 0 |
| Random Forest | A / B | 0.7161 / 0.8152 | 0.7161 / 0.8152 | 0 |
| HistGB | A / B | 0.7354 / 0.8250 | 0.7354 / 0.8250 | 0 |
| MLP | A / B | 0.7628 / 0.8300 | 0.7652 / 0.8314 | −0.0024 / −0.0015 |
| Voting | A / B | 0.7567 / 0.8281 | 0.7582 / 0.8299 | −0.0015 / −0.0018 |
| Stacking | A / B | 0.7661 / 0.8342 | 0.7680 / 0.8361 | −0.0019 / −0.0019 |

Los modelos deterministas se reproducen exactamente; la red neuronal y los ensambles que la incluyen varían unas milésimas al reentrenar. Esto confirma que muestra y partición son las mismas.

### 5.3. Resultados en prueba (499 398 eventos sin duplicados, 53.0 % señal)

| Modelo | Conj. | AUC | IC 95 % | Exactitud |
|---|---|---|---|---|
| Regresión logística | A | 0.5959 | 0.5943 – 0.5974 | 0.5668 |
| Random Forest | A | 0.7195 | 0.7181 – 0.7209 | 0.6598 |
| HistGB | A | 0.7374 | 0.7360 – 0.7387 | 0.6733 |
| MLP | A | 0.7607 | 0.7594 – 0.7620 | 0.6932 |
| Voting | A | 0.7575 | 0.7562 – 0.7588 | 0.6915 |
| **Stacking** | A | **0.7659** | 0.7646 – 0.7672 | 0.6975 |
| Regresión logística | B | 0.6843 | 0.6828 – 0.6857 | 0.6415 |
| Random Forest | B | 0.8148 | 0.8137 – 0.8160 | 0.7351 |
| HistGB | B | 0.8249 | 0.8237 – 0.8260 | 0.7426 |
| MLP | B | 0.8289 | 0.8278 – 0.8301 | 0.7477 |
| Voting | B | 0.8277 | 0.8265 – 0.8288 | 0.7468 |
| **Stacking** | B | **0.8337** | 0.8326 – 0.8348 | 0.7506 |

**Prueba frente a validación.** La diferencia de AUC es menor de 0.004 en todos los casos (la mayor: Random Forest A, +0.0033), por lo que la selección de modelos no sobreajustó la validación.

**Ganancia de B sobre A en prueba:**

| Modelo | A | B | B − A |
|---|---|---|---|
| Regresión logística | 0.5959 | 0.6843 | 0.0884 |
| Random Forest | 0.7195 | 0.8148 | 0.0954 |
| HistGB | 0.7374 | 0.8249 | 0.0875 |
| MLP | 0.7607 | 0.8289 | 0.0682 |
| Voting | 0.7575 | 0.8277 | 0.0701 |
| Stacking | 0.7659 | 0.8337 | 0.0678 |

![AUC en prueba, conjunto A frente a B](figuras/prueba_auc_A_vs_B.png)

![Curvas ROC en prueba](figuras/prueba_roc.png)

![Matrices de confusión del mejor modelo de cada conjunto (umbral 0.5)](figuras/prueba_confusion.png)

## 6. Conclusiones y análisis complementario

### 6.1. Importancia de las variables

Importancia por permutación con HistGB sobre el conjunto de **validación** (3 repeticiones, métrica AUC): la caída del AUC al barajar cada variable. Las cifras describen a HistGB, no al stacking.

| Conjunto B | Caída del AUC | Conjunto A | Caída del AUC |
|---|---|---|---|
| `m_bb` | 0.1145 | `lepton_pt` | 0.0663 |
| `m_wwbb` | 0.0885 | `jet1_pt` | 0.0662 |
| `m_wbb` | 0.0711 | `jet1_btag` | 0.0559 |
| `jet1_pt` | 0.0368 | `lepton_eta` | 0.0520 |
| `m_jjj` | 0.0350 | `missing_energy_magnitude` | 0.0405 |
| `m_jlv` | 0.0271 | `jet2_btag` | 0.0380 |
| `lepton_pt` | 0.0215 | `jet2_pt` | 0.0366 |
| `m_jj` | 0.0133 | `jet3_btag` | 0.0211 |

Las siete variables de alto nivel suman 0.354 de caída frente a 0.115 de las 21 de bajo nivel (suma indicativa, no exacta, porque hay correlación entre masas). Las variables `phi` casi no importan. Los valores completos están en `resultados/importancia_variables.csv`.

![Importancia por permutación](figuras/importancia_variables.png)

### 6.2. Costo contra beneficio

Con el conjunto B, pasar de la regresión logística a HistGB sube el AUC de 0.684 a 0.825 por medio minuto de entrenamiento. Después los rendimientos decrecen: la red le saca 0.004 a HistGB con seis veces más tiempo, y el stacking 0.005 a la red con cuatro veces más. La excepción es el conjunto A, donde la red supera a HistGB por 0.023, por lo que si solo se dispone de lo que mide el detector la red sí justifica su costo.

![AUC en prueba frente al tiempo de entrenamiento](figuras/prueba_costo.png)

### 6.3. Respuesta a la pregunta

- **¿Se distinguen señal y fondo con solo bajo nivel?** Sí, de forma moderada: AUC de 0.766 con el mejor modelo (0.5 sería azar).
- **¿Cuánto aportan las de alto nivel?** Entre 0.068 y 0.095 de AUC según el modelo, hasta 0.834. Aportan menos a los modelos que construyen combinaciones no lineales por su cuenta (red neuronal, ensambles) y más a los lineales y a los árboles.
- **¿Cuáles?** `m_bb`, `m_wwbb` y `m_wbb`.

## 7. Limitaciones

- **Tamaño de la muestra.** 500 000 de 11 millones de eventos; la curva de aprendizaje de HistGB no se había aplanado, sobre todo con el conjunto A.
- **Búsqueda de hiperparámetros moderada.** A lo sumo 8 combinaciones por modelo, con 100 000 filas y 3 pliegues; redes más grandes o una búsqueda más amplia podrían cambiar la comparación A frente a B.
- **Importancia de variables.** Describe a HistGB y está afectada por la correlación entre masas.
- **Ruido de entrenamiento.** Reentrenar la red cambia el AUC unas ±0.002; diferencias menores entre MLP, Voting y Stacking no son concluyentes.
- **Datos simulados.** No hay garantía de que las cifras se mantengan con datos reales de un detector.
- **Coincidencias entre prueba y muestra.** Aunque ya no hay duplicados dentro de cada conjunto, 1 223 filas de la prueba (0.24 %) tienen exactamente los mismos valores en las 28 variables que algún evento de la muestra de trabajo (entrenamiento o validación). No se eliminaron. Como cada fila coincidente es un evento que el modelo pudo ver en el entrenamiento, el efecto esperado sobre el AUC es mínimo, pero no se midió.

## 8. Reproducibilidad

**Entorno.** Python 3.14 y las versiones fijadas en `requirements.txt` (numpy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, pyarrow 24.0.0, joblib 1.5.2). Los `.joblib` solo se cargan con la misma versión de scikit-learn y joblib.

**Pasos.**

1. Descargar `HIGGS.csv.gz` de https://archive.ics.uci.edu/dataset/280/higgs (no hace falta descomprimirlo; pandas lo lee directamente).
2. Ejecutar `00_muestreo` con `RUTA_CSV` apuntando al archivo.
3. (Opcional) `03_modelado` para repetir la búsqueda; si no, `04_evaluacion` usa `resultados/mejores_parametros.json`.
4. Ejecutar `04_evaluacion` (unos 40 minutos si debe entrenar todos los modelos, casi todo el stacking) y después `05_conclusiones`.

**Reglas del proyecto.** Semilla 42 en todo; el conjunto de prueba se usa una sola vez; la partición se hace antes de cualquier transformación; el preprocesamiento va dentro de un `Pipeline`.

**Archivos que no se versionan:** `data/` (parquet), `modelos/` (~600 MB) y `resultados/probas_prueba.npz` (41 MB). Los CSV de `resultados/` y `mejores_parametros.json` sí.

## 9. Referencias

- Baldi, P., Sadowski, P. y Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep learning. *Nature Communications*, 5, 4308.
- Hanley, J. A. y McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Whiteson, D. (2014). HIGGS [conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5V312
