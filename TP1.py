import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')


print("--- 0. Fetching Wine Quality dataset ---")
wine_quality = fetch_ucirepo(id=186) 

# Extraemos características y etiquetas
X = wine_quality.data.features.copy()
y = wine_quality.data.targets.copy()

print("\n--- 1. Limpieza de datos ---")

# 1.1 Variables categóricas
print("Manejando variables categóricas...")
# La variable "color" es categórica (red/white). Usamos one-hot encoding (get_dummies) para convertirla a 0s y 1s.
# drop_first=True evita colinealidad (evita crear dos columnas cuando con una basta).
if 'color' in X.columns:
    X = pd.get_dummies(X, columns=['color'], drop_first=True, dtype=int)
    print(" -> Se aplicó OneHotEncoding a la variable 'color'.")

# 1.2 Valores faltantes
missing_x = X.isnull().sum().sum()
missing_y = y.isnull().sum().sum()
if missing_x > 0 or missing_y > 0:
    print(f" -> Se encontraron {missing_x} valores faltantes en X y {missing_y} en y. Se eliminarán los registros incompletos.")
    df = pd.concat([X, y], axis=1).dropna()
    y = df[['quality']]
    X = df.drop(columns=['quality'])
else:
    print(" -> No se encontraron valores faltantes en el dataset.")

# 1.3 Outliers (Usando IQR - Rango Intercuartílico)
print("Filtrando outliers usando el método IQR...")
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
# Filtramos filas donde las variables numéricas estén muy por fuera del límite (1.5 * IQR)
numeric_cols = [c for c in X.columns if not c.startswith('color_')]
mask = ~((X[numeric_cols] < (Q1[numeric_cols] - 1.5 * IQR[numeric_cols])) | 
            (X[numeric_cols] > (Q3[numeric_cols] + 1.5 * IQR[numeric_cols]))).any(axis=1)

X = X[mask]
y = y[mask]
print(f" -> Tamaño del dataset tras eliminar outliers: {X.shape[0]} muestras (originalmente ~6497).")

# 1.4 Train/Test split
print("\n--- 2. Regresión lineal simple ---")
print("Separando el dataset en Entrenamiento (80%) y Prueba (20%)...")
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1.4 Escalado de características
print("Escalando las características usando StandardScaler (clave para la regularización)...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# 2.2 Validación cruzada y Entrenamiento Regresión Lineal pura
print("Ejecutando K-Fold Cross Validation (K=5) sobre el conjunto de Entrenamiento...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
lr_model = LinearRegression()

# Usamos cross_validate con métrica de RMSE negativo (sklearn lo maneja negativo para maximizar).
results_lr = cross_validate(lr_model, X_train, y_train, cv=kf,
                            scoring='neg_root_mean_squared_error',
                            return_train_score=True)

rmse_train_lr = -results_lr['train_score'].mean()
rmse_val_lr = -results_lr['test_score'].mean()
print(f"\n[Modelo 1] Regresión Lineal Simple:")
print(f" -> RMSE Train: {rmse_train_lr:.4f} | RMSE Validación: {rmse_val_lr:.4f}")

# 3. Regresión polinómica y Regularización
print("\n--- 3. Regresión Polinómica e hiperparámetros ---")
# 3.1 Transformación polinómica
grado = 2
poly = PolynomialFeatures(degree=grado, include_bias=False)

# Importante: Primero transformamos a polinomio los RAW y luego escalamos TODAS las combinaciones polinomiales
X_train_poly_raw = poly.fit_transform(X_train_raw)
X_test_poly_raw = poly.transform(X_test_raw)

scaler_poly = StandardScaler()
X_train_poly = scaler_poly.fit_transform(X_train_poly_raw)
X_test_poly = scaler_poly.transform(X_test_poly_raw)

print(f"Cantidad de variables originales: {X_train.shape[1]} -> Características polinomiales (Grado {grado}): {X_train_poly.shape[1]}")

# 3.2 Entrenamiento del modelo de regresión lineal sobre polinomio
results_poly_lr = cross_validate(lr_model, X_train_poly, y_train, cv=kf,
                                    scoring='neg_root_mean_squared_error',
                                    return_train_score=True)
rmse_train_poly = -results_poly_lr['train_score'].mean()
rmse_val_poly = -results_poly_lr['test_score'].mean()
print(f"\n[Modelo 2] Regresión Polinómica Pura (Grado {grado}):")
print(f" -> RMSE Train: {rmse_train_poly:.4f} | RMSE Validación: {rmse_val_poly:.4f}")

# 3.3 Regularización Lasso (L1)
print(f"\n[Modelo 3] Evaluando Regularización Lasso (L1) en características polinómicas...")
lambdas = [0.001, 0.01, 0.1, 1.0]

best_model = None
best_rmse_val = float('inf')
best_desc = ""

for alpha in lambdas:
    lasso_model = Lasso(alpha=alpha, random_state=42, max_iter=10000)
    results_lasso = cross_validate(lasso_model, X_train_poly, y_train, cv=kf,
                                    scoring='neg_root_mean_squared_error',
                                    return_train_score=True)
    
    rmse_train_lasso = -results_lasso['train_score'].mean()
    rmse_val_lasso = -results_lasso['test_score'].mean()
    print(f"   Lasso (alpha={alpha:>5}) -> RMSE Train: {rmse_train_lasso:.4f} | RMSE Val: {rmse_val_lasso:.4f}")
    
    # Guardamos el mejor modelo Lasso (basado en Validacion RMSE)
    if rmse_val_lasso < best_rmse_val:
        best_rmse_val = rmse_val_lasso
        best_model = lasso_model
        best_desc = f"Regresión Lasso (Grado {grado}, alpha={alpha})"
        
# Comparar con modelos no regularizados
if rmse_val_lr < best_rmse_val:
    best_rmse_val = rmse_val_lr
    best_model = lr_model
    best_desc = "Regresión Lineal Simple"
    X_train_best = X_train
    X_test_best = X_test
else:
    X_train_best = X_train_poly
    X_test_best = X_test_poly
    
if rmse_val_poly < best_rmse_val:
    best_rmse_val = rmse_val_poly
    best_model = lr_model
    best_desc = f"Regresión Polinómica Pura (Grado {grado})"
    X_train_best = X_train_poly
    X_test_best = X_test_poly

print("\n--- 4 y 5. Evaluación Final y Comparación ---")
print(f"El mejor modelo (con Menor RMSE en Validación) fue:\n {best_desc}  (RMSE Val = {best_rmse_val:.4f})")

# Reentrenando en todo el conjunto de entrenamiento y evaluando en TEST
print(f"\nReentrenando el mejor modelo con TODO el conjunto de Train y evaluando frente al conjunto de Test...")
best_model.fit(X_train_best, y_train)

y_pred_test = best_model.predict(X_test_best)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
print(f" => RMSE en el conjunto de TEST (Datos no vistos): {rmse_test:.4f}")

# Mostramos algunos de los coeficientes para entender qué hizo Lasso
if "Lasso" in best_desc:
    coeficientes_activos = sum(best_model.coef_ != 0)
    print(f" -> Modelo Lasso descartó variables innecesarias. Features activas: {coeficientes_activos} de {X_train_poly.shape[1]}")

