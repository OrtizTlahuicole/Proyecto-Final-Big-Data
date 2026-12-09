import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

Path("modelos").mkdir(exist_ok=True)
Path("resultados").mkdir(exist_ok=True)

df = pd.read_csv("datos/velocidad_procesada.csv")
df["fecha"] = pd.to_datetime(df["fecha"])
df = df.sort_values("fecha").reset_index(drop=True)

base = ["vialidad", "ubicacion", "sentido"]
objetivo = "velocidad"

def preparar(datos):
    x = datos.copy()

    x["tramo"] = x[base].astype(str).agg(" | ".join, axis=1)
    x["fin_semana"] = (x["dia_semana"] >= 5).astype(int)

    x["hora_sin"] = np.sin(2*np.pi*x["hora"]/24)
    x["hora_cos"] = np.cos(2*np.pi*x["hora"]/24)

    x["dia_sin"] = np.sin(2*np.pi*x["dia_semana"]/7)
    x["dia_cos"] = np.cos(2*np.pi*x["dia_semana"]/7)

    x["hora_cat"] = x["hora"].astype(str)
    x["dia_cat"] = x["dia_semana"].astype(str)

    return x

df = preparar(df)

categoricas = base + ["tramo", "hora_cat", "dia_cat"]

variables = categoricas + [
    "hora", "dia_semana", "fin_semana",
    "hora_sin", "hora_cos", "dia_sin", "dia_cos"
]

ajuste = df[df["fecha"] < "2016-01-19"]
validacion = df[
    (df["fecha"] >= "2016-01-19") &
    (df["fecha"] < "2016-01-25")
]
entrenamiento = df[df["fecha"] < "2016-01-25"]
prueba = df[df["fecha"] >= "2016-01-25"]

print("\nDIVISION TEMPORAL")
print("Ajuste:", len(ajuste))
print("Validacion:", len(validacion))
print("Entrenamiento final:", len(entrenamiento))
print("Prueba final:", len(prueba))

def evaluar(nombre, reales, pred):
    return {
        "modelo": nombre,
        "MAE": mean_absolute_error(reales, pred),
        "RMSE": np.sqrt(mean_squared_error(reales, pred)),
        "R2": r2_score(reales, pred)
    }

def crear_perfiles(datos):
    niveles = [
        ["vialidad"],
        ["tramo"],
        ["tramo", "hora"],
        ["tramo", "hora", "fin_semana"],
        ["tramo", "hora", "dia_semana"]
    ]

    tablas = []

    for claves in niveles:
        tabla = datos.groupby(claves)[objetivo].agg(
            mediana="median", n="count"
        ).reset_index()
        tablas.append((claves, tabla))

    return {
        "global": float(datos[objetivo].median()),
        "tablas": tablas
    }

def predecir_perfiles(perfiles, datos):
    pred = np.full(len(datos), perfiles["global"])

    for claves, tabla in perfiles["tablas"]:
        unido = datos[claves].merge(
            tabla, on=claves, how="left", sort=False
        )

        n = unido["n"].fillna(0).to_numpy()
        mediana = unido["mediana"].fillna(0).to_numpy()

        peso = n / (n + 4)
        pred = peso * mediana + (1-peso) * pred

    return pred

perfiles = crear_perfiles(ajuste)

pred_val = {
    "Perfil historico": predecir_perfiles(
        perfiles, validacion
    )
}

configuraciones = {
    "CatBoost profundidad 6": {
        "depth": 6,
        "learning_rate": 0.08,
        "loss_function": "RMSE"
    },
    "CatBoost profundidad 8": {
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "MAE"
    }
}

iteraciones = {}

for nombre, config in configuraciones.items():

    print("\nENTRENANDO:", nombre, flush=True)

    modelo = CatBoostRegressor(
        iterations=1000,
        eval_metric="MAE",
        cat_features=categoricas,
        random_seed=42,
        thread_count=6,
        verbose=100,
        allow_writing_files=False,
        **config
    )

    modelo.fit(
        ajuste[variables],
        ajuste[objetivo],
        eval_set=(
            validacion[variables],
            validacion[objetivo]
        ),
        early_stopping_rounds=80,
        use_best_model=True
    )

    iteraciones[nombre] = modelo.tree_count_

    pred_val[nombre] = modelo.predict(
        validacion[variables]
    )

    for peso in [0.25, 0.50]:
        candidato = f"{nombre} + perfil {peso}"

        pred_val[candidato] = (
            (1-peso)*pred_val[nombre] +
            peso*pred_val["Perfil historico"]
        )

comparacion = pd.DataFrame([
    evaluar(nombre, validacion[objetivo], pred)
    for nombre, pred in pred_val.items()
]).sort_values("MAE")

comparacion.to_csv(
    "resultados/validacion_modelos_v2.csv",
    index=False
)

print("\nCOMPARACION EN VALIDACION")
print(comparacion.to_string(index=False))

ganador = comparacion.iloc[0]["modelo"]

print("\nMODELO SELECCIONADO:", ganador)

perfiles_finales = crear_perfiles(entrenamiento)

joblib.dump(
    perfiles_finales,
    "modelos/perfiles_v2.joblib"
)

modelo_final = None
peso_perfil = 1.0

if ganador != "Perfil historico":

    nombre_base = ganador.split(" + perfil")[0]

    peso_perfil = (
        float(ganador.split(" + perfil ")[1])
        if " + perfil " in ganador else 0.0
    )

    modelo_final = CatBoostRegressor(
        iterations=iteraciones[nombre_base],
        eval_metric="MAE",
        cat_features=categoricas,
        random_seed=42,
        thread_count=6,
        verbose=100,
        allow_writing_files=False,
        **configuraciones[nombre_base]
    )

    modelo_final.fit(
        entrenamiento[variables],
        entrenamiento[objetivo]
    )

    modelo_final.save_model("modelos/catboost_v2.cbm")

def predecir(datos):

    historico = predecir_perfiles(
        perfiles_finales, datos
    )

    if modelo_final is None:
        pred = historico
    else:
        pred = (
            (1-peso_perfil) *
            modelo_final.predict(datos[variables]) +
            peso_perfil * historico
        )

    return np.clip(pred, 0, 150)

predicciones = predecir(prueba)

metricas_v2 = pd.DataFrame([
    evaluar(ganador, prueba[objetivo], predicciones)
])

metricas_v1 = pd.read_csv(
    "respaldo_v1/metricas_modelo.csv"
)

metricas = pd.concat(
    [metricas_v1, metricas_v2],
    ignore_index=True
)

metricas.to_csv(
    "resultados/metricas_v2.csv", index=False
)

salida = prueba[["fecha"] + base + [
    "hora", "dia_semana"
]].copy()

salida["velocidad_real"] = prueba[objetivo].to_numpy()
salida["velocidad_predicha"] = predicciones
salida["error_absoluto"] = abs(
    salida["velocidad_real"] -
    salida["velocidad_predicha"]
)

salida.to_csv(
    "resultados/predicciones_v2.csv", index=False
)

# Velocidad de referencia por tramo: percentil 85.
referencias = entrenamiento.groupby(base).agg(
    velocidad_referencia=("velocidad",
                          lambda x: x.quantile(0.85)),
    n_entrenamiento=("velocidad", "count")
).reset_index()

referencias.to_csv(
    "resultados/referencias_tramos.csv", index=False
)

# Predicciones para todos los tramos conocidos,
# los siete dias y las 24 horas.
horarios = pd.DataFrame([
    {"dia_semana": d, "hora": h}
    for d in range(7)
    for h in range(24)
])

escenarios = referencias.merge(
    horarios, how="cross"
)

escenarios = preparar(escenarios)

escenarios["velocidad_predicha"] = predecir(escenarios)

escenarios["indice_circulacion"] = (
    escenarios["velocidad_predicha"] /
    escenarios["velocidad_referencia"]
)

escenarios["condicion"] = np.select(
    [
        escenarios["indice_circulacion"] >= 0.8,
        escenarios["indice_circulacion"] >= 0.6,
        escenarios["indice_circulacion"] >= 0.4
    ],
    ["Fluida", "Moderada", "Lenta"],
    default="Congestion estimada"
)

escenarios[base + [
    "dia_semana", "hora",
    "velocidad_referencia",
    "n_entrenamiento",
    "velocidad_predicha",
    "indice_circulacion",
    "condicion"
]].to_csv(
    "resultados/escenarios_movilidad.csv",
    index=False
)

with open("modelos/configuracion_v2.json", "w") as f:
    json.dump({
        "modelo": ganador,
        "peso_perfil": peso_perfil,
        "variables": variables,
        "iteraciones": iteraciones
    }, f, indent=2, ensure_ascii=False)

print("\n========== METRICAS FINALES ==========")
print(metricas.to_string(index=False))

anterior = metricas_v1[
    metricas_v1["modelo"] == "Random Forest"
].iloc[0]

nuevo = metricas_v2.iloc[0]

print("\n========== CAMBIOS RESPECTO A V1 ==========")
print("Reduccion MAE:",
      round(100*(1-nuevo["MAE"]/anterior["MAE"]), 2), "%")
print("Reduccion RMSE:",
      round(100*(1-nuevo["RMSE"]/anterior["RMSE"]), 2), "%")
print("Cambio R2:",
      round(nuevo["R2"]-anterior["R2"], 4))

print("\nEscenarios generados:", len(escenarios))
print("PROCESO COMPLETADO")
