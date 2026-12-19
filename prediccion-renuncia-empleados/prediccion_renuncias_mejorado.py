from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# En Python normal se guardan las figuras; en un notebook también se muestran.
try:
    EN_NOTEBOOK = get_ipython() is not None
except NameError:
    EN_NOTEBOOK = False

if not EN_NOTEBOOK:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

SEMILLA = 42
FIGURAS = Path("figuras")
DATOS = Path("data")
FIGURAS.mkdir(exist_ok=True)
DATOS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")
COLOR_0 = "#4C78A8"
COLOR_1 = "#E45756"


def guardar_figura(fig, nombre):
    """Guarda la figura y la muestra si se ejecuta en un notebook."""
    fig.tight_layout()
    fig.savefig(FIGURAS / nombre, dpi=180, bbox_inches="tight")
    if EN_NOTEBOOK:
        plt.show()
    plt.close(fig)


print("Versiones de bibliotecas:")
print("NumPy:", np.__version__, "| pandas:", pd.__version__,
      "| scikit-learn:", sklearn.__version__)
print("Semilla de generación y entrenamiento:", SEMILLA)


# %% 2. Creación del dataset
# Se conserva el escenario de 400 empleados del trabajo original.
N = 400
rng = np.random.default_rng(SEMILLA)

# Edad y antigüedad: nadie inicia a trabajar antes de los 18 años.
edad = rng.integers(22, 61, N)
tope_antiguedad = np.minimum(edad - 18, 20)
antiguedad = np.array([rng.integers(0, limite + 1) for limite in tope_antiguedad])

# Puesto simulado: 0 = junior, 1 = semisenior, 2 = senior, 3 = jefe.
# Se usa solamente para generar salarios y otras características.
nivel = np.where(antiguedad <= 2, 0,
        np.where(antiguedad <= 6, 1,
        np.where(antiguedad <= 12, 2, 3)))

# A mayor puesto y antigüedad, mayor salario.
sueldo_base = np.array([650, 1100, 1750, 2600])[nivel]
salario = sueldo_base + antiguedad * 45 + rng.normal(0, 110, N)
salario = np.clip(salario.round(2), 480, 4200)

# Los cargos operativos tienen más horas extras; los altos, más proyectos.
horas_extra = np.clip(
    rng.poisson(np.array([8, 7, 5, 4])[nivel], N) + rng.integers(0, 4, N), 0, 20
)
proyectos = np.clip(rng.poisson(np.array([3, 4, 5, 6])[nivel], N), 1, 10)
distancia = np.clip(rng.gamma(2.2, 9.0, N).round(1), 1, 80)
capacitaciones = rng.binomial(5, np.array([0.25, 0.35, 0.45, 0.55])[nivel], N)

# El ascenso es más probable a medida que aumenta la antigüedad.
prob_ascenso = np.clip(0.05 + 0.03 * antiguedad, 0.05, 0.45)
ascenso = rng.binomial(1, prob_ascenso)

# La satisfacción disminuye por sobrecarga y distancia; mejora con
# el salario relativo, las capacitaciones y los ascensos.
salario_relativo = (salario - salario.mean()) / salario.std()
puntos_satisfaccion = (
    3.0 - 0.085 * horas_extra - 0.012 * distancia
    + 0.45 * salario_relativo + 0.16 * capacitaciones
    + 0.55 * ascenso + rng.normal(0, 0.55, N)
)
satisfaccion = np.clip(np.round(puntos_satisfaccion), 1, 5).astype(int)

# El desempeño mejora con capacitación y satisfacción, pero baja
# con exceso de proyectos y horas extra.
puntos_desempeno = (
    0.62 + 0.035 * capacitaciones + 0.030 * satisfaccion
    - 0.014 * np.maximum(proyectos - 5, 0) - 0.006 * horas_extra
    + rng.normal(0, 0.08, N)
)
evaluacion = np.clip(puntos_desempeno, 0, 1).round(2)

# Variable objetivo: riesgo simulado de renunciar en los próximos seis meses.
# Los coeficientes son supuestos del escenario, no estimaciones de una empresa.
riesgo = (
    1.50
    - 0.78 * satisfaccion
    + 0.115 * horas_extra
    + 0.022 * distancia
    - 0.00055 * salario
    - 0.95 * ascenso
    - 0.22 * capacitaciones
    - 1.30 * evaluacion
    + 0.085 * np.maximum(proyectos - 5, 0)
    - 0.030 * np.minimum(antiguedad, 10)
    # Supuesto: mayor rotación alrededor de los 29 años.
    + 0.9 * np.exp(-0.5 * ((edad - 29) / 6) ** 2)
    # Insatisfacción combinada con horas extras: riesgo adicional.
    + 0.085 * np.maximum(3 - satisfaccion, 0) * np.maximum(horas_extra - 8, 0)
    + rng.normal(0, 0.45, N)
)

# La función sigmoide convierte el riesgo en una probabilidad de 0 a 1.
# El resultado es probabilístico: no todos los empleados de alto riesgo renuncian.
probabilidad = 1 / (1 + np.exp(-riesgo))
renuncia = rng.binomial(1, probabilidad)

df = pd.DataFrame({
    "edad": edad,
    "años_en_empresa": antiguedad,
    "salario_mensual": salario,
    "horas_extra_semana": horas_extra,
    "satisfaccion_laboral": satisfaccion,
    "num_proyectos_año": proyectos,
    "distancia_casa_trabajo_km": distancia,
    "ultima_evaluacion_desempeño": evaluacion,
    "capacitaciones_recibidas": capacitaciones,
    "tiene_ascenso_ultimos_2_años": ascenso,
    "renuncia": renuncia
})

# Verificación de calidad: cantidad de registros, rangos y valores faltantes.
rangos = {
    "edad": (22, 60), "años_en_empresa": (0, 20),
    "salario_mensual": (480, 4200), "horas_extra_semana": (0, 20),
    "satisfaccion_laboral": (1, 5), "num_proyectos_año": (1, 10),
    "distancia_casa_trabajo_km": (1, 80),
    "ultima_evaluacion_desempeño": (0, 1),
    "capacitaciones_recibidas": (0, 5),
    "tiene_ascenso_ultimos_2_años": (0, 1), "renuncia": (0, 1)
}
assert len(df) >= 300 and df.shape[1] == 11
assert not df.isna().any().any(), "Hay datos faltantes"
assert (df["años_en_empresa"] <= df["edad"] - 18).all()
for columna, (minimo, maximo) in rangos.items():
    assert df[columna].between(minimo, maximo).all(), columna
assert set(df["renuncia"]) == {0, 1}

df.to_csv(DATOS / "dataset_renuncias.csv", index=False, encoding="utf-8-sig")
print("\nDATASET:", df.shape)
print("Valores faltantes:", df.isna().sum().sum())
print("Filas duplicadas:", df.duplicated().sum())
print(df.head().to_string(index=False))


# %% 3. Estadísticas descriptivas
estadisticas = df.describe().T
print(estadisticas.round(3).to_string())
estadisticas.round(3).to_csv(DATOS / "estadisticas_descriptivas.csv", encoding="utf-8-sig")


# %% 4. Mapa de calor y correlaciones con la renuncia
corr = df.corr(numeric_only=True)
correlaciones = corr["renuncia"].drop("renuncia").sort_values(key=abs, ascending=False)
print("Tres correlaciones más fuertes con renuncia:")
print(correlaciones.head(3).round(4).to_string())
correlaciones.to_csv(DATOS / "correlaciones_renuncia.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            linewidths=0.5, annot_kws={"size": 8}, ax=ax)
ax.set_title("Matriz de correlación de Pearson")
guardar_figura(fig, "01_heatmap_correlacion.png")


# %% 5. Distribución de clases
conteo = df["renuncia"].value_counts().sort_index()
porcentaje = conteo / N * 100
tabla_clases = pd.DataFrame({"Empleados": conteo, "Porcentaje": porcentaje})
print(tabla_clases.round(2).to_string())

fig, ax = plt.subplots(figsize=(6, 4))
barras = ax.bar(["Permanece (0)", "Renuncia (1)"], conteo, color=[COLOR_0, COLOR_1])
for barra, n, p in zip(barras, conteo, porcentaje):
    ax.text(barra.get_x() + barra.get_width() / 2, n + 4,
            f"{n} ({p:.1f}%)", ha="center")
ax.set_ylim(0, conteo.max() * 1.2)
ax.set_ylabel("Número de empleados")
ax.set_title("Distribución de la variable objetivo")
guardar_figura(fig, "02_distribucion_renuncia.png")


# %% 6. Boxplot de salario
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x="renuncia", y="salario_mensual", hue="renuncia",
            palette=[COLOR_0, COLOR_1], legend=False, ax=ax)
ax.set_xticks([0, 1], ["Permanece", "Renuncia"])
ax.set_xlabel("Resultado del empleado")
ax.set_ylabel("Salario mensual (USD)")
ax.set_title("Salario mensual según renuncia")
guardar_figura(fig, "03_boxplot_salario.png")


# %% 7. Boxplot de satisfacción
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x="renuncia", y="satisfaccion_laboral", hue="renuncia",
            palette=[COLOR_0, COLOR_1], legend=False, ax=ax)
ax.set_xticks([0, 1], ["Permanece", "Renuncia"])
ax.set_xlabel("Resultado del empleado")
ax.set_ylabel("Satisfacción laboral (1 a 5)")
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_title("Satisfacción laboral según renuncia")
guardar_figura(fig, "04_boxplot_satisfaccion.png")

medianas = df.groupby("renuncia")[[
    "salario_mensual", "satisfaccion_laboral",
    "horas_extra_semana", "ultima_evaluacion_desempeño"
]].median()
print("Medianas por clase:")
print(medianas.round(2).to_string())


# %% 8. División de datos y configuración de modelos
X = df.drop(columns="renuncia")
y = df["renuncia"]

# Estratificar conserva aproximadamente el porcentaje de cada clase.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEMILLA, stratify=y
)
print("Entrenamiento:", len(X_train), "| Prueba:", len(X_test))
print("Clases en entrenamiento:", y_train.value_counts().sort_index().to_dict())
print("Clases en prueba:", y_test.value_counts().sort_index().to_dict())

# Los tres algoritmos solicitados por la guía.
algoritmos = {
    "Regresión Logística": LogisticRegression(max_iter=1000, random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEMILLA),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEMILLA)
}

# Pipeline ajusta StandardScaler SOLO con los datos de entrenamiento.
# También evita la fuga de información dentro de cada fold de validación.
modelos = {
    nombre: Pipeline([("escalador", StandardScaler()), ("modelo", algoritmo)])
    for nombre, algoritmo in algoritmos.items()
}


# %% 9. Validación cruzada y elección del mejor modelo
# Se usan los 320 casos de entrenamiento, nunca los 80 casos de prueba.
# F1 prioriza un equilibrio entre precisión y recall para la clase minoritaria.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

resultados_cv = []
for nombre, modelo in modelos.items():
    f1 = cross_val_score(modelo, X_train, y_train, scoring="f1", cv=cv)
    resultados_cv.append({
        "Modelo": nombre,
        **{f"Fold {i + 1}": valor for i, valor in enumerate(f1)},
        "F1 medio": f1.mean(),
        "Desviación estándar": f1.std()
    })

tabla_cv = pd.DataFrame(resultados_cv).set_index("Modelo")
mejor_nombre = tabla_cv["F1 medio"].idxmax()
print(tabla_cv.round(4).to_string())
print("\nMejor modelo según F1 medio de validación:", mejor_nombre)
tabla_cv.round(4).to_csv(DATOS / "validacion_cruzada.csv", encoding="utf-8-sig")


# %% 10. Optimización del modelo seleccionado con GridSearchCV
# Se prueban como mínimo tres hiperparámetros de cada posible ganador.
if mejor_nombre == "Regresión Logística":
    parametros = {
        "modelo__C": [0.01, 0.1, 1, 10],
        "modelo__solver": ["liblinear", "lbfgs"],
        "modelo__class_weight": [None, "balanced"]
    }
elif mejor_nombre == "Random Forest":
    parametros = {
        "modelo__n_estimators": [100, 200, 300],
        "modelo__max_depth": [4, 8, None],
        "modelo__min_samples_leaf": [1, 3, 5]
    }
else:
    parametros = {
        "modelo__n_estimators": [50, 100, 200],
        "modelo__learning_rate": [0.02, 0.05, 0.1],
        "modelo__max_depth": [2, 3, 4]
    }

# Se ajusta el pipeline completo dentro de cada partición de entrenamiento.
busqueda = GridSearchCV(modelos[mejor_nombre], parametros, scoring="f1",
                        cv=cv, n_jobs=1, refit=True)
busqueda.fit(X_train, y_train)
modelo_optimizado = busqueda.best_estimator_

print("Combinaciones probadas:", len(busqueda.cv_results_["params"]))
print("Mejores hiperparámetros:", busqueda.best_params_)
print(f"Mejor F1 en validación cruzada: {busqueda.best_score_:.4f}")

# Analizar el impacto de cada hiperparámetro mediante el rango del F1 medio.
resultados_grid = pd.DataFrame(busqueda.cv_results_)
resultados_grid.to_csv(DATOS / "resultados_gridsearch.csv", index=False, encoding="utf-8-sig")
impactos = []
for parametro in parametros:
    medias = resultados_grid.groupby("param_" + parametro, dropna=False)["mean_test_score"].mean()
    impacto = medias.max() - medias.min()
    impactos.append({"Hiperparámetro": parametro.replace("modelo__", ""), "Rango F1 medio": impacto})
    print(f"{parametro}:\n{medias.round(4).to_string()}\nRango: {impacto:.4f}")

tabla_impactos = pd.DataFrame(impactos).sort_values("Rango F1 medio", ascending=False)
tabla_impactos.to_csv(DATOS / "impacto_hiperparametros.csv", index=False, encoding="utf-8-sig")
print("Mayor impacto según el rango de medias:", tabla_impactos.iloc[0]["Hiperparámetro"])


# %% 11. Evaluación final de los tres modelos en el conjunto de prueba
# La selección y la optimización ya se hicieron sin utilizar el conjunto de prueba.
def calcular_metricas(y_real, y_pred, y_prob):
    """Calcula las cinco métricas requeridas para la clase renuncia = 1."""
    return {
        "Accuracy": accuracy_score(y_real, y_pred),
        "Precisión": precision_score(y_real, y_pred, zero_division=0),
        "Recall": recall_score(y_real, y_pred, zero_division=0),
        "F1-Score": f1_score(y_real, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_real, y_prob)
    }


resultados = []
predicciones = {}

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    predicciones[nombre] = (y_pred, y_prob)
    resultados.append({"Modelo": nombre, **calcular_metricas(y_test, y_pred, y_prob)})

tabla_metricas = pd.DataFrame(resultados).set_index("Modelo")
print(tabla_metricas.round(4).to_string())
tabla_metricas.round(4).to_csv(DATOS / "metricas_3_modelos.csv", encoding="utf-8-sig")
print("Accuracy de predecir siempre que permanece:", round((y_test == 0).mean(), 4))


# %% 12. Curvas ROC comparadas
fig, ax = plt.subplots(figsize=(7, 5.5))
for nombre, (_, y_prob) in predicciones.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, lw=2, label=f"{nombre} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC = 0.500)")
ax.set_xlabel("Tasa de falsos positivos")
ax.set_ylabel("Tasa de verdaderos positivos (Recall)")
ax.set_title("Curvas ROC de los tres modelos")
ax.legend(loc="lower right", fontsize=8)
guardar_figura(fig, "05_curvas_roc.png")


# %% 13. Matrices de confusión de los tres modelos
def mostrar_matriz(nombre, y_pred, archivo):
    matriz = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matriz.ravel()
    print(f"{nombre}: VN={tn}, FP={fp}, FN={fn}, VP={tp}")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matriz, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Permanece", "Renuncia"],
                yticklabels=["Permanece", "Renuncia"], ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")
    ax.set_title(nombre)
    guardar_figura(fig, archivo)
    return tn, fp, fn, tp


matrices = []
for i, (nombre, (y_pred, _)) in enumerate(predicciones.items(), start=6):
    tn, fp, fn, tp = mostrar_matriz(nombre, y_pred, f"{i:02d}_matriz_confusion.png")
    matrices.append({"Modelo": nombre, "VN": tn, "FP": fp, "FN": fn, "VP": tp})


# %% 14. Importancia de variables de Random Forest y Gradient Boosting
for i, nombre in enumerate(["Random Forest", "Gradient Boosting"], start=9):
    # Los clasificadores están dentro del pipeline, después del escalador.
    importancias = modelos[nombre].named_steps["modelo"].feature_importances_
    importancia = pd.Series(importancias, index=X.columns).sort_values()
    print(f"\nVariables más importantes - {nombre}:")
    print(importancia.sort_values(ascending=False).head(5).round(4).to_string())
    importancia.sort_values(ascending=False).to_csv(
        DATOS / f"importancia_{i:02d}.csv", encoding="utf-8-sig", header=["Importancia"]
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    importancia.plot.barh(ax=ax, color="#54A24B" if i == 9 else "#E45756")
    ax.set_xlabel("Importancia relativa")
    ax.set_title(f"Importancia de variables - {nombre}")
    guardar_figura(fig, f"{i:02d}_importancia_variables.png")


# %% 15. Comparación del modelo base frente al optimizado
y_pred_opt = modelo_optimizado.predict(X_test)
y_prob_opt = modelo_optimizado.predict_proba(X_test)[:, 1]

comparacion = pd.DataFrame({
    "Modelo base": tabla_metricas.loc[mejor_nombre],
    "Modelo optimizado": calcular_metricas(y_test, y_pred_opt, y_prob_opt)
})
comparacion["Diferencia"] = comparacion["Modelo optimizado"] - comparacion["Modelo base"]
print(f"Modelo elegido: {mejor_nombre}")
print(comparacion.round(4).to_string())
comparacion.round(4).to_csv(DATOS / "base_vs_optimizado.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 4.5))
comparacion[["Modelo base", "Modelo optimizado"]].plot.bar(
    ax=ax, color=[COLOR_0, "#F58518"], rot=0
)
for barras in ax.containers:
    ax.bar_label(barras, fmt="%.3f", padding=3, fontsize=8)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Valor de la métrica")
ax.set_title(f"{mejor_nombre}: modelo base vs. optimizado")
guardar_figura(fig, "11_base_vs_optimizado.png")


# %% 16. Matriz del modelo optimizado y resumen final
tn, fp, fn, tp = mostrar_matriz(
    f"{mejor_nombre} optimizada", y_pred_opt, "12_matriz_optimizada.png"
)
matrices.append({"Modelo": mejor_nombre + " (optimizado)", "VN": tn, "FP": fp, "FN": fn, "VP": tp})
pd.DataFrame(matrices).to_csv(DATOS / "matrices_confusion.csv", index=False, encoding="utf-8-sig")

# La recomendación se basa en el F1 de validación, no en ajustar el test.
print("\nRESULTADOS FINALES")
print("Modelo seleccionado:", mejor_nombre)
print("F1 base en validación:", round(tabla_cv.loc[mejor_nombre, "F1 medio"], 4))
print("F1 optimizado en validación:", round(busqueda.best_score_, 4))
print("F1 optimizado en prueba:", round(comparacion.loc["F1-Score", "Modelo optimizado"], 4))
print("Recuerda: estos resultados son de un escenario simulado.")
print("Para utilizar el modelo en una empresa se necesitaría validación con datos reales.")
print("Proceso terminado. Resultados en data/ y figuras/.")
