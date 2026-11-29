# Buscando la aguja en el pajar del LHC: cuánta información de los eventos de Higgs capturan los modelos sin ayuda de los físicos

*Leonardo de Jesús Esquivel Palacios, Fernando Tapia Martínez y Ángel Noel Pérez Martínez*

## Resumen

El dataset HIGGS (UCI) contiene 11 millones de colisiones simuladas, cada una descrita por 21 variables de bajo nivel (lo que mide el detector) y 7 variables de alto nivel (masas invariantes que calculan los físicos a partir de las anteriores). Con una muestra de 500 000 eventos comparamos cuatro algoritmos de aprendizaje (regresión logística, bosque aleatorio, gradient boosting y una red neuronal) y dos ensambles (voto suave y stacking) en dos escenarios: solo con variables de bajo nivel (conjunto A) y con las 28 variables (conjunto B). Las variables de alto nivel mejoran el AUC entre 0.068 y 0.095 según el modelo. Aun sin ellas, los modelos no lineales separan señal de fondo de forma útil: el mejor (stacking) alcanza un AUC de 0.766 en un conjunto de prueba de 500 000 eventos, frente a 0.834 con las 28 variables. La red neuronal y el stacking son los que menos dependen de las variables de alto nivel, lo que sugiere que reconstruyen por sí solos parte de la información que esas masas resumen. Las tres masas que más pesan son `m_bb`, `m_wwbb` y `m_wbb`. El stacking supera a la red neuronal por solo 0.005 de AUC con cuatro veces más tiempo de entrenamiento.

**Palabras clave:** bosón de Higgs, clasificación, CRISP-DM, ensambles, redes neuronales, importancia por permutación.

## 1. Introducción

Detectar un bosón de Higgs en un colisionador es un problema de aguja en un pajar: los eventos de interés (señal) son raros y se parecen mucho a otros procesos con partículas finales similares (fondo). Tradicionalmente los físicos ayudan al análisis calculando variables de alto nivel, como masas invariantes que combinan varias partículas medidas. Los trabajos de aprendizaje profundo sobre este problema han mostrado que una red lo bastante grande puede aprender por sí sola gran parte de esa información a partir de las variables de bajo nivel (Baldi, Sadowski y Whiteson, 2014).

Este proyecto plantea esa misma pregunta con recursos modestos, bajo la metodología CRISP-DM:

> ¿Se pueden distinguir eventos con bosón de Higgs de eventos de fondo usando solo las variables de bajo nivel, y cuánto aportan las de alto nivel?

Respondemos con tres comparaciones: (i) el mismo modelo con y sin las variables de alto nivel; (ii) distintas familias de modelos, incluidas estrategias de ensamble (bagging, boosting, voto y stacking); y (iii) el rendimiento frente al costo de entrenamiento.

## 2. Datos

Usamos el dataset HIGGS (Whiteson, 2014; CC BY 4.0), formado por 11 millones de eventos simulados con 28 variables y una etiqueta binaria (señal o fondo). Las variables son:

- **Bajo nivel (21):** momento transverso (`pt`), pseudorrapidez (`eta`) y ángulo (`phi`) del leptón y de los cuatro jets, la etiqueta de quark *b* (`btag`) de cada jet, y la magnitud y el ángulo de la energía faltante.
- **Alto nivel (7):** `m_jj`, `m_jjj`, `m_lv`, `m_jlv`, `m_bb`, `m_wbb` y `m_wwbb`, masas invariantes que combinan varias de las anteriores.

Trabajamos con dos subconjuntos del archivo original, ambos con semilla fija (42): una **muestra de 500 000 eventos** tomada al azar de los primeros 10.5 millones, y un **conjunto de prueba** formado por los últimos 500 000 eventos, reservado para la evaluación final. En ambos se eliminaron las filas repetidas (534 en la muestra y 602 en la prueba, que queda con 499 398 eventos).

### 2.1. Exploración

La muestra no tiene valores nulos y está casi balanceada (53.1 % señal). Hay 534 filas duplicadas (0.1 %), todas de fondo y sin etiquetas contradictorias. Las variables ya vienen normalizadas, el `btag` toma solo tres valores por jet y los ángulos `phi` son uniformes e idénticos en ambas clases. Las masas y los momentos transversos tienen colas largas hacia la derecha (asimetría de 6.6 en `m_jj`, de 5.0 en `m_jjj`), pero esos extremos son física real y no se eliminan.

Ninguna variable de bajo nivel separa bien por sí sola: con un árbol pequeño, la mejor alcanza un AUC de 0.55 (la energía faltante). Entre las de alto nivel destacan `m_bb` (0.67), `m_wwbb` (0.61), `m_wbb` (0.61) y `m_jjj` (0.60), mientras que `m_jj` y `m_lv` casi no separan. Las masas están muy correlacionadas entre sí (`m_wbb`–`m_wwbb`: 0.89; `m_jj`–`m_jjj`: 0.80), lo que importará al interpretar la importancia de variables.

![Distribución de las variables de alto nivel, señal frente a fondo](figuras/eda_alto_nivel.png)

## 3. Métodos

### 3.1. Preparación

Se eliminaron los 534 duplicados, de modo que ninguna copia pudiera caer en entrenamiento y su gemela en validación (quedaron 499 466 eventos). La muestra se dividió de forma estratificada en **entrenamiento (399 572)** y **validación (99 894)**. Todo el preprocesamiento va dentro de un `Pipeline` de scikit-learn, por lo que el escalador se ajusta únicamente con los datos de entrenamiento de cada pliegue.

Para los modelos sensibles a la escala (regresión logística y red neuronal) se estandarizan las variables. Sobre las de cola larga se probó además $\log(1+x)$: perjudicó levemente a la regresión logística (−0.005 de AUC) y ayudó levemente a la red con el conjunto A, por lo que se aplica solo en la red. Los árboles no reciben transformación alguna.

### 3.2. Modelos

| Modelo | Familia | Preprocesamiento |
|---|---|---|
| Regresión logística | Lineal | Estandarización |
| Random Forest (200 árboles) | Bagging de árboles | Ninguno |
| HistGradientBoosting | Boosting de árboles | Ninguno |
| MLP | Red neuronal | Estandarización y $\log(1+x)$ |
| Voting (voto suave) | Promedio igualitario de los cuatro anteriores | — |
| Stacking | Regresión logística sobre las probabilidades de los cuatro, con validación cruzada interna de 3 pliegues | — |

Cada modelo se entrenó con los dos conjuntos de variables. Los hiperparámetros se ajustaron con `RandomizedSearchCV`, validación cruzada de 3 pliegues, a lo sumo 8 combinaciones por modelo y una submuestra de 100 000 filas de entrenamiento; después cada modelo se reentrenó con las casi 400 000 filas completas.

### 3.3. Evaluación

La métrica principal es el **AUC**, que no depende del umbral y es apropiada con clases casi balanceadas; se reporta además la exactitud con umbral 0.5. Los modelos se compararon en validación y el conjunto de prueba se usó **una sola vez**, al final, sin reajustar nada. Los intervalos de confianza del AUC en prueba se calcularon con la aproximación de Hanley y McNeil (1982). La importancia de variables se calculó por permutación sobre validación, no sobre prueba.

## 4. Resultados

### 4.1. Rendimiento en prueba

| Modelo | AUC, conjunto A | AUC, conjunto B | B − A | Exactitud A | Exactitud B |
|---|---|---|---|---|---|
| Regresión logística | 0.596 | 0.684 | 0.088 | 0.567 | 0.641 |
| Random Forest | 0.719 | 0.815 | 0.095 | 0.660 | 0.735 |
| HistGB | 0.737 | 0.825 | 0.088 | 0.673 | 0.743 |
| MLP | 0.761 | 0.829 | 0.068 | 0.693 | 0.748 |
| Voting | 0.758 | 0.828 | 0.070 | 0.691 | 0.747 |
| **Stacking** | **0.766** | **0.834** | 0.068 | 0.697 | 0.751 |

Con 499 398 eventos de prueba, el intervalo de confianza del 95 % del AUC mide unos ±0.001 en todos los modelos, por lo que las diferencias de la tabla son reales salvo las menores de 0.002. Además, el AUC en prueba difiere del de validación en menos de 0.004, lo que indica que la selección de modelos no sobreajustó la validación.

![AUC en prueba por modelo y conjunto de variables, con intervalos de confianza del 95 %](figuras/prueba_auc_A_vs_B.png)

### 4.2. Cuánto aportan las variables de alto nivel

Pasar del conjunto A al B mejora todos los modelos, pero no por igual. La regresión logística y los árboles ganan entre 0.088 y 0.095; la red neuronal y los ensambles, entre 0.068 y 0.070. Una lectura es que la red puede aproximar por sí sola parte de la información de las masas, mientras que los árboles, que cortan una variable a la vez, la reconstruyen peor. Aun así, con una red pequeña y 400 000 filas la diferencia no desaparece.

### 4.3. Importancia de las variables

La importancia por permutación (caída del AUC de HistGB al barajar una variable, en validación) muestra, con el conjunto B, que las tres variables que más pesan son masas: `m_bb` (0.115), `m_wwbb` (0.089) y `m_wbb` (0.071). Las siete masas suman una caída de 0.354 frente a 0.115 de las 21 de bajo nivel, aunque estas sumas no son exactas porque las variables están correlacionadas. Sin las masas (conjunto A), el modelo se apoya en `lepton_pt` y `jet1_pt` (0.066 cada una), `jet1_btag` (0.056), `lepton_eta` (0.052) y `missing_energy_magnitude` (0.041). Las variables angulares `phi` casi no aportan.

![Importancia por permutación de las variables (HistGB, validación)](figuras/importancia_variables.png)

### 4.4. Costo contra beneficio

| Modelo | Minutos de entrenamiento (A / B) | AUC en prueba (A / B) |
|---|---|---|
| Regresión logística | 0.01 / 0.01 | 0.596 / 0.684 |
| HistGB | 0.4 / 0.5 | 0.737 / 0.825 |
| Random Forest | 1.0 / 1.8 | 0.719 / 0.815 |
| MLP | 3.0 / 3.1 | 0.761 / 0.829 |
| Voting* | 4.4 / 5.5 | 0.758 / 0.828 |
| Stacking | 12.5 / 13.5 | 0.766 / 0.834 |

\* Suma de los tiempos de sus cuatro modelos base.

Pasar de la regresión logística a un modelo no lineal es la mejora importante (de 0.68 a 0.82 con B por medio minuto de cómputo). Después los rendimientos decrecen: la red le saca 0.004 a HistGB con B a cambio de seis veces más tiempo, y el stacking le saca 0.005 a la red con cuatro veces más. La excepción es el conjunto A, donde la red supera a HistGB por 0.023. El Voting no mejora a la red sola, porque promedia con el mismo peso a la regresión logística, que es mucho más débil; el stacking le asigna un peso negativo pequeño y concentra casi todo en HistGB y la red.

![AUC en prueba frente al tiempo de entrenamiento](figuras/prueba_costo.png)

## 5. Discusión

**Respuesta a la pregunta.** Con solo variables de bajo nivel sí se distinguen señal y fondo, aunque de manera moderada (AUC de 0.76 con el mejor modelo, frente a 0.5 del azar). Las variables de alto nivel elevan ese valor a 0.83. El hallazgo cualitativo más interesante es que la ventaja de las masas depende del modelo: es mayor para los modelos que no pueden construir combinaciones no lineales con facilidad y menor para los que sí, en la línea de lo reportado para redes profundas por Baldi et al. (2014).

**Interpretación.** Que `m_bb`, `m_wwbb` y `m_wbb` encabecen la importancia es coherente con la física del problema: el Higgs se desintegra con frecuencia en quarks *b*, y las masas que combinan jets con *b-tag* resumen esa señal. Sin ellas, el modelo recurre a los momentos transversos, a la etiqueta *b* y a la energía faltante.

**Recomendación práctica.** Si interesa la mejor métrica, el stacking; si interesa el equilibrio, la red neuronal, que está a 0.005 de AUC con una cuarta parte del tiempo; y si se dispone de las variables de alto nivel y poco cómputo, HistGB, que con ellas llega a 0.825 en medio minuto.

### 5.1. Limitaciones

- Se usaron 500 000 de los 11 millones de eventos. La curva de aprendizaje de HistGB seguía subiendo al llegar a 400 000 filas (de 0.646 con 10 000 a 0.727 con A, y de 0.779 a 0.822 con B), así que más datos mejorarían los modelos flexibles, sobre todo con el conjunto A. La regresión logística, en cambio, se estanca desde 10 000 filas.
- La búsqueda de hiperparámetros fue moderada (a lo sumo 8 combinaciones, 100 000 filas, 3 pliegues). Una búsqueda más amplia o redes más grandes podrían acercar más el conjunto A al B.
- La importancia por permutación describe a HistGB, no al stacking, y las masas correlacionadas se reparten la importancia entre sí.
- Reentrenar la red neuronal cambia el AUC en unas ±0.002, por lo que diferencias menores entre MLP, Voting y Stacking no son concluyentes.
- Los eventos son simulados; no hay garantía de que las cifras se mantengan con datos reales de un detector.

## 6. Conclusiones

1. Las variables de bajo nivel bastan para separar señal de fondo mejor que el azar, con un AUC de hasta 0.766; con las 28 variables el máximo es 0.834.
2. Las variables de alto nivel aportan entre 0.068 y 0.095 de AUC, y aportan menos a los modelos que aprenden combinaciones no lineales (red neuronal y ensambles).
3. Las masas `m_bb`, `m_wwbb` y `m_wbb` son las variables más informativas del conjunto completo.
4. Los modelos lineales no son competitivos; entre los no lineales, los rendimientos decrecen rápidamente y el stacking solo supera por 0.005 al mejor modelo individual.
5. Los resultados en prueba coinciden con los de validación (diferencias menores de 0.004), con lo que la comparación de modelos es confiable dentro de este diseño.

## Reproducibilidad

Código y notebooks en el repositorio del proyecto. El flujo completo parte de `HIGGS.csv.gz` con semilla 42: `00_muestreo` genera los parquet, `03_modelado` ajusta hiperparámetros (`resultados/mejores_parametros.json`), `04_evaluacion` entrena los modelos finales y evalúa en prueba una sola vez, y `05_conclusiones` produce las cifras de importancia y costo. Al reentrenar, LogReg, Random Forest y HistGB reproducen el AUC de validación con cuatro decimales; MLP, Voting y Stacking varían hasta 0.0024.

## Referencias

- Baldi, P., Sadowski, P. y Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep learning. *Nature Communications*, 5, 4308.
- Hanley, J. A. y McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Whiteson, D. (2014). HIGGS [conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5V312
