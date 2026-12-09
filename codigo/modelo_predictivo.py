import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

df = pd.read_csv("datos/velocidad_procesada.csv")
df["fecha"] = pd.to_datetime(df["fecha"])
df = df.sort_values("fecha")

categoricas = ["vialidad", "ubicacion", "sentido"]
numericas = ["hora", "dia_semana"]
variables = categoricas + numericas

entrenamiento = df[df["fecha"] < "2016-01-25"]
prueba = df[df["fecha"] >= "2016-01-25"]

X_train = entrenamiento[variables]
y_train = entrenamiento["velocidad"]

X_test = prueba[variables]
y_test = prueba["velocidad"]

preprocesamiento = ColumnTransformer([
    ("categoricas", OneHotEncoder(
        handle_unknown="ignore"
    ), categoricas),
    ("numericas", "passthrough", numericas)
])

modelo = Pipeline([
    ("preprocesamiento", preprocesamiento),
    ("regresor", RandomForestRegressor(
        n_estimators=60,
        max_depth=18,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=4
    ))
])

print("ENTRENAMIENTO DEL MODELO", flush=True)
print("Registros de entrenamiento:", len(X_train))
print("Registros de prueba:", len(X_test))

modelo.fit(X_train, y_train)

print("ENTRENAMIENTO COMPLETADO", flush=True)

predicciones = modelo.predict(X_test)

referencia = np.full(len(y_test), y_train.mean())

metricas = []

for nombre, pred in [
    ("Media de entrenamiento", referencia),
    ("Random Forest", predicciones)
]:
    metricas.append({
        "modelo": nombre,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred)
    })

tabla = pd.DataFrame(metricas)

print("\nMETRICAS DE EVALUACION")
print(tabla.to_string(index=False))

tabla.to_csv("resultados/metricas_modelo.csv", index=False)

salida = prueba[["fecha"] + variables].copy()
salida["velocidad_real"] = y_test.to_numpy()
salida["velocidad_predicha"] = predicciones

salida.to_csv("resultados/predicciones.csv", index=False)

joblib.dump(modelo, "modelos/random_forest.joblib")

print("\nARCHIVOS GENERADOS CORRECTAMENTE")
