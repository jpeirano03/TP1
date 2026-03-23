# Respuestas Trabajo Práctico 1: Regresión e Introducción a la evaluación de modelos

## 1. Limpieza de datos

### 1.1 Variables categóricas
El dataset *Wine Quality* cuenta con una variable conceptualmente categórica provista en algunos merges: el color del vino (Tinto o Blanco). 
**Estrategia:** Se utilizó la estrategia de codificación *One-Hot Encoding* (a través de `pd.get_dummies(drop_first=True)`). 
**Justificación:** Los modelos de regresión lineal requieren valores exclusivamente numéricos para poder operar métricas de distancias y multiplicaciones matriciales. Al usar `drop_first=True`, evitamos la colinealidad perfecta (la "trampa de las variables ficticias") creando solo una columna que actúa como variable dicotómica: si el vino es blanco toma el valor 1, si es tinto toma el valor 0.

### 1.2 Valores faltantes
**Estrategia:** Se procedió a identificar y, en caso de existir, se programó la eliminación de las filas enteras (usando `dropna()`).
**Justificación:** El dataset de *Wine Quality* original no contiene valores faltantes (0 NaNs encontrados durante el preprocesamiento). De haberlos habido, eliminar filas es preferible a imputar dado que la cantidad de datos es abultada (~6500 originales) y de este modo nos aseguramos de no introducir sesgos adicionales asumiendo promedios o medianas computadas de manera genérica, manteniendo la distribución fidedigna de calidad de vino.

### 1.3 Outliers
**Estrategia:** Se utilizó el criterio algorítmico del Rango Intercuartílico (IQR) para la detección de valores atípicos. Se purgaron las filas que contenían valores por fuera del rango de aceptación $[Q1 - 1.5 \times IQR, \ Q3 + 1.5 \times IQR]$ en cualquiera de sus variables numéricas. 
**Justificación:** Fue prioritario eliminarlos porque el modelo de *Regresión Lineal* utilizado en el TP tiene como base minimizar el Error Cuadrático Medio (MSE/RMSE), un método de descenso que se caracteriza por ser **extremadamente sensible** a valores atípicos. Un solo outlier con un valor astronómico puede desviar catastróficamente la pendiente de la regresión hiperplanar. Limpiarlos derivó en un dataset de 5024 muestras útiles con una capacidad de regresión estadísticamente mucho más robusta frente al ruido.

### 1.4 Características y Escalado
**Estrategia:** Se incluyeron *todas y cada una* de las variables numéricas originales. Posteriormente se aplicó un escalado mediante un `StandardScaler` que obliga a cada variable a poseer media 0 y desviación típica 1.
**Justificación:** Fue **esencial y obligatorio** escalar los datos porque el TP requirió la evaluación paramétrica de un modelo con *Regularización L1 (Lasso)*. Esta modalidad penaliza la magnitud absoluta de los coeficientes de las variables en la función de costo. Si la escala natural difiere astronómicamente (por ejemplo, "densidad" varía entre 0.9 y 1, frente a "dióxido de azufre" que alcanza las decenas/centenas), Lasso penalizaría erróneamente más a algunas variables simplemente obedeciendo las unidades nominales arbitrarias en las que se las midió. Escalar los datos nivela la "importancia penal" inicial de las variables para el modelo L1.

---

## 2. Regresión Lineal Simple

### 2.1 Separación de datos
**Estrategia:** Se separó aleatoriamente el dataset filtrado en un porcentaje del 80% para Entrenamiento (*Train*) y 20% guardado para Prueba (*Test*). 
**Explicación y Justificación:** Es un paso excluyente el hecho de apartar un porcentaje de los datos "vírgenes" (*Test set*) a los que nuestro sistema de modelos **jamás** sea expuesto en ningún punto del entrenamiento y la optimización. El set de entrenamiento (80%) se utilizó de materia prima para la regularización cruzada y cálculo de error. El de *test* sirvió como la barrera de "prueba de fuego final" a fin de simular cuán bueno es el modelo respondiendo frente a datos completamente en la naturaleza y fuera de banda, logrando un pronóstico puro y sin sesgos de sobre-optimización.

---

## 3. y 4. Entrenamiento y Evaluación (Validación Cruzada)

Se utilizó *K-Fold Cross-Validation* con $K=5$ particiones aleatorias **exclusivamente sobre el conjunto de Entrenamiento** para no ver los datos del Test real. Utilizando la raíz cuadrada del error medio (`neg_root_mean_squared_error` en `cross_validate`) obtuvimos el RMSE directo:

**Resultados computados durante la validación cruzada (RMSE en calidad num):**
* [Modelo 1] **Regresión Lineal Simple:** RMSE Train = `0.7352` | RMSE Validación = `0.7379`
* [Modelo 2] **Polinómica Pura (Grado 2):** RMSE Train = `0.6883` | RMSE Validación = `0.7075`
* [Modelo 3] **Lasso (Polinomio Grado 2, alpha=0.001):** RMSE Train = `0.7032` | RMSE Validación = `0.7138`
* [Modelo 4] **Lasso (Polinomio Grado 2, alpha=0.010):** RMSE Train = `0.7265` | RMSE Validación = `0.7293`
* [Modelo 5] **Lasso (Polinomio Grado 2, alpha=0.100):** RMSE Train = `0.7651` | RMSE Validación = `0.7661`
* [Modelo 6] **Lasso (Polinomio Grado 2, alpha=1.000):** RMSE Train = `0.8639` | RMSE Validación = `0.8639`

*(Nota: Un RMSE menor es mejor indicador de predicción de la calidad del vino)*

---

## 5. Comparación de modelos (Preguntas de cierre)

### 1. ¿Qué modelo obtuvo menor error?
El modelo que obtuvo de forma definitiva el menor error de validación cruzada fue la **Regresión Polinómica Pura (Grado 2)**, arrojando un **RMSE Val = 0.7075**.
En principio, la Regresión pura superó empíricamente a las regresiones regularizadas por Lasso. Esto se debe a que la transformación de las 11 características originales al Grado 2 introdujo en total cerca de 77 variables dependientes. Ya que superamos las 4000 observaciones en el entrenamiento, obtenemos una relación mayor a las 50 filas por característica. Ante este contexto masivo de filas, el modelo casi no sufrió varianza/sobreajuste (*overfitting*). En consecuencia, introducir penalización L1 (Lasso) limitó de sobremanera la precisión que la regresión no penalizada fue capaz de encontrar libremente en su optimización ordinaria minimocuadrática.

### 2. Si tuvieran que implementar uno de los modelos en una aplicación real, ¿cuál elegirían? Justificar.
Elegiría implementar para la producción final a la **Regresión Polinómica Pura (Grado 2)**. 
**Justificación:** Primeramente, es nuestro el modelo con mejor poder predictivo objetivo (posee el mínimo error en validación). Además, aplicar grados polinomiales 2 (77 parámetros numéricos) no implica costo de ram un peso en tiempo de computo o latencia crítico comparado a evaluar las 11 originales en un entorno en producción. La introducción de penalización de *Lasso* habría sido realmente útil y elegida de manera estricta si la aplicación operaba a Grado polinómico 3 o 4 u operaba con la variable *Name* introduciendo decenas de nuevas dummy variables superando la cantidad de filas observacionales.

### 3. Si tuvieran que vendernos o publicar esa aplicación, ¿qué RMSE me dirían que esperan que tenga cuando se utilice?
Reportaría un RMSE firme y sin sesgos de optimización de **0.6870** puntos de calidad.
**¿Por qué?:** Al haber hallado en el punto 2 superior a la *Regresión Polinómica de Grado 2* como nuestro mejor algoritmo ajustado al contexto, el paso último de rigor fue tomar **todos los datos de aprendizaje al 100% y reentrenar**. Luego se le ocultó el target predictivo perteneciente a los datos el conjunto guardado (*Test*) y lo pusimos a estimar las cualidades de tales vinos sin conocer la verdad. Se cotejó predicción *versus* realidad inexploradamente dando un RMSE de `0.6870`, convirtiéndolo en nuestra cota de error teóricamente fundamentada ante futuros vinos y potenciales clientes, libre de estimaciones sesgadas.
