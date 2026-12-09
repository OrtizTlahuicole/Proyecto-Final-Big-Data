import json
import re
import unicodedata
from pathlib import Path

import requests
import pandas as pd
import streamlit as st
import folium

from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "datos/cartografia_automatica.geojson"

COLORES = {
    "Fluida": "#27d49b",
    "Moderada": "#f5c451",
    "Lenta": "#fb923c",
    "Congestion estimada": "#f45b69"
}


def normalizar(texto):

    texto = unicodedata.normalize(
        "NFKD", str(texto)
    ).encode("ascii", "ignore").decode().upper()

    texto = re.sub(
        r"[^A-Z0-9]+", " ", texto
    ).strip()

    return re.sub(
        r"^(AVENIDA|AV) ", "", texto
    )


def identificar(nombre, vialidades):

    nombre = normalizar(nombre)

    candidatos = []

    for via in vialidades:

        clave = normalizar(via)

        alias = [clave]

        if clave == "TLALPAN":
            alias += ["CALZADA DE TLALPAN"]

        elif clave == "PERIFERICO":
            alias += ["ANILLO PERIFERICO"]

        elif clave == "INSURGENTES":
            alias += [
                "INSURGENTES NORTE",
                "INSURGENTES SUR",
                "INSURGENTES CENTRO"
            ]

        elif clave == (
            "EJE TRONCAL METROPOLITANO EJE 3 ORIENTE"
        ):
            alias += ["EJE 3 ORIENTE"]

        elif clave == "EJE CENTRAL LAZARO CARDENAS":
            alias += [
                "EJE CENTRAL",
                "LAZARO CARDENAS"
            ]

        for opcion in alias:

            exacta = nombre == opcion

            eje = opcion.startswith("EJE ") and bool(
                re.search(
                    r"(^| )" + re.escape(opcion) + r"( |$)",
                    nombre
                )
            )

            if exacta or eje:
                candidatos.append(via)

    candidatos = list(set(candidatos))

    if len(candidatos) == 1:
        return candidatos[0]

    return None


def geometria_valida(geometria):

    if not geometria:
        return False

    tipo = geometria.get("type")

    coordenadas = geometria.get(
        "coordinates", []
    )

    if tipo == "LineString":
        lineas = [coordenadas]

    elif tipo == "MultiLineString":
        lineas = coordenadas

    else:
        return False

    try:
        return bool(lineas) and all(
            len(linea) >= 2 and all(
                -100 < punto[0] < -98
                and 18 < punto[1] < 20
                for punto in linea
            )
            for linea in lineas
        )
    except (TypeError, IndexError):
        return False


def obtener_semovi(vialidades):

    api = (
        "https://datos.cdmx.gob.mx/api/3/action/package_show"
    )

    respuesta = requests.get(
        api,
        params={
            "id": "vialidades-de-la-ciudad-de-mexico"
        },
        timeout=10
    )

    respuesta.raise_for_status()

    recursos = respuesta.json()["result"]["resources"]

    resultados = []

    for recurso in recursos:

        if recurso.get("format", "").upper() != "GEOJSON":
            continue

        respuesta = requests.get(
            recurso["url"],
            timeout=25
        )

        respuesta.raise_for_status()

        geo = respuesta.json()

        for feature in geo.get("features", []):

            geometria = feature.get("geometry")

            if not geometria_valida(geometria):
                continue

            propiedades = feature.get("properties") or {}

            posibles = {
                identificar(valor, vialidades)
                for valor in propiedades.values()
                if isinstance(valor, str)
            }

            posibles.discard(None)

            if len(posibles) != 1:
                continue

            resultados.append({
                "type": "Feature",
                "geometry": geometria,
                "properties": {
                    "vialidad": posibles.pop(),
                    "fuente": "SEMOVI"
                }
            })

    return resultados


def obtener_openstreetmap(vialidades):

    patron = (
        "Eje|Insurgentes|Zaragoza|Tlalpan|"
        "Perif[eé]rico|Chapultepec|Camarones|"
        "Eduardo Molina|Marina Nacional|"
        "Aquiles Serd[aá]n|M[eé]xico.*Tacuba|"
        "Rub[eé]n Dar[ií]o|"
        "R[ií]o San Joaqu[ií]n|Universidad|"
        "L[aá]zaro C[aá]rdenas|503"
    )

    bbox = "19.17,-99.35,19.60,-98.98"

    consultas = []

    for campo in [
        "name", "alt_name", "official_name", "ref"
    ]:

        consultas.append(
            'way["highway"~'
            '"^(motorway|trunk|primary|secondary|tertiary)$"]'
            f'["{campo}"~"{patron}",i]({bbox});'
        )

    query = (
        "[out:json][timeout:35];("
        + "".join(consultas)
        + ");out geom;"
    )

    respuesta = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": query},
        timeout=50
    )

    respuesta.raise_for_status()

    resultados = []

    for elemento in respuesta.json().get("elements", []):

        tags = elemento.get("tags", {})

        posibles = {
            identificar(tags.get(campo, ""), vialidades)
            for campo in [
                "name", "alt_name", "official_name", "ref"
            ]
        }

        posibles.discard(None)

        if len(posibles) != 1:
            continue

        puntos = [
            [p["lon"], p["lat"]]
            for p in elemento.get("geometry", [])
        ]

        geometria = {
            "type": "LineString",
            "coordinates": puntos
        }

        if not geometria_valida(geometria):
            continue

        resultados.append({
            "type": "Feature",
            "geometry": geometria,
            "properties": {
                "vialidad": posibles.pop(),
                "fuente": "OpenStreetMap"
            }
        })

    return resultados


def descargar_cartografia(vialidades):

    features = []

    errores = []

    try:
        features.extend(
            obtener_semovi(vialidades)
        )
    except Exception as error:
        errores.append(f"SEMOVI: {error}")

    cubiertas = {
        f["properties"]["vialidad"]
        for f in features
    }

    faltantes = [
        via for via in vialidades
        if via not in cubiertas
    ]

    if faltantes:

        try:

            features.extend(
                obtener_openstreetmap(faltantes)
            )

        except Exception as error:

            errores.append(
                f"OpenStreetMap: {error}"
            )

    if features:

        CACHE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        CACHE.write_text(
            json.dumps({
                "type": "FeatureCollection",
                "features": features
            }, ensure_ascii=False),
            encoding="utf-8"
        )

    return features, errores


def mostrar_mapa(escenario):

    st.subheader(
        "🗺️ Mapa interactivo de movilidad — CDMX"
    )

    st.caption(
        "Estimaciones históricas por corredor vial. "
        "No representan tráfico en tiempo real."
    )

    vialidades = sorted(
        pd.read_csv(
            ROOT / "resultados/escenarios_movilidad.csv",
            usecols=["vialidad"]
        )["vialidad"].unique()
    )

    actualizar = st.button(
        "🔄 Actualizar cartografía"
    )

    features = []

    if CACHE.exists():

        try:

            features = json.loads(
                CACHE.read_text(encoding="utf-8")
            ).get("features", [])

        except Exception:
            features = []

    primera_vez = not st.session_state.get(
        "cartografia_intentada", False
    )

    if actualizar or (not features and primera_vez):

        with st.spinner(
            "Obteniendo la cartografía real de CDMX..."
        ):

            nuevos, errores = descargar_cartografia(
                vialidades
            )

        st.session_state[
            "cartografia_intentada"
        ] = True

        if nuevos:
            features = nuevos

        if errores:
            with st.expander("Estado de las fuentes cartográficas"):
                for error in errores:
                    st.write(error)

    resumen = escenario.groupby("vialidad").agg(
        velocidad=("velocidad_predicha", "mean"),
        indice=("indice_circulacion", "median"),
        tramos=("ubicacion", "size")
    ).reset_index()

    datos = resumen.set_index(
        "vialidad"
    ).to_dict("index")

    mapa = folium.Map(
        location=[19.4326, -99.1332],
        zoom_start=11,
        tiles="CartoDB dark_matter",
        control_scale=True
    )

    folium.TileLayer(
        "OpenStreetMap",
        name="Mapa de calles"
    ).add_to(mapa)

    elementos = []

    for feature in features:

        vialidad = feature["properties"]["vialidad"]

        if vialidad not in datos:
            continue

        fila = datos[vialidad]

        indice = float(fila["indice"])

        if indice >= 0.8:
            condicion = "Fluida"

        elif indice >= 0.6:
            condicion = "Moderada"

        elif indice >= 0.4:
            condicion = "Lenta"

        else:
            condicion = "Congestion estimada"

        elementos.append({
            "type": "Feature",
            "geometry": feature["geometry"],
            "properties": {
                "vialidad": vialidad,
                "velocidad": (
                    f"{fila['velocidad']:.2f} km/h"
                ),
                "indice": f"{indice:.1%}",
                "condicion": condicion,
                "tramos": int(fila["tramos"]),
                "color": COLORES[condicion],
                "fuente": feature["properties"]["fuente"]
            }
        })

    cubiertas = {
        f["properties"]["vialidad"]
        for f in elementos
    }

    st.metric(
        "Vialidades representadas en el mapa",
        f"{len(cubiertas)}/{len(resumen)}"
    )

    if elementos:

        campos = [
            "vialidad",
            "velocidad",
            "indice",
            "condicion",
            "tramos",
            "fuente"
        ]

        etiquetas = [
            "Vialidad",
            "Velocidad estimada",
            "Índice de circulación",
            "Condición",
            "Tramos",
            "Cartografía"
        ]

        capa = folium.GeoJson(
            {
                "type": "FeatureCollection",
                "features": elementos
            },
            name="Circulación estimada",
            style_function=lambda feature: {
                "color": feature["properties"]["color"],
                "weight": 6,
                "opacity": 0.9
            },
            highlight_function=lambda feature: {
                "weight": 9,
                "opacity": 1
            },
            tooltip=folium.GeoJsonTooltip(
                fields=campos,
                aliases=etiquetas
            ),
            popup=folium.GeoJsonPopup(
                fields=campos,
                aliases=etiquetas
            )
        ).add_to(mapa)

        if len(resumen) == 1:
            mapa.fit_bounds(capa.get_bounds())

    else:

        st.warning(
            "El mapa base está disponible, pero no se "
            "obtuvieron geometrías coincidentes. "
            "Comprueba tu conexión y pulsa Actualizar cartografía."
        )

    folium.LayerControl().add_to(mapa)

    leyenda = """
    <div style="
        position:fixed;
        bottom:35px;
        left:20px;
        z-index:9999;
        background:#111e30;
        padding:14px;
        color:white;
        border:1px solid #486278;
        border-radius:12px;
        font-size:13px;">
        <b>🚦 Circulación estimada</b><br>
        🟢 Fluida: ≥80%<br>
        🟡 Moderada: 60–80%<br>
        🟠 Lenta: 40–60%<br>
        🔴 Congestión estimada: &lt;40%
    </div>
    """

    mapa.get_root().html.add_child(
        folium.Element(leyenda)
    )

    st_folium(
        mapa,
        height=640,
        use_container_width=True,
        returned_objects=[]
    )

    st.caption(
        "Fuentes cartográficas: SEMOVI y OpenStreetMap. "
        "Mapa base: © OpenStreetMap contributors, © CARTO. "
        "El color corresponde a la condición agregada "
        "del corredor, no a una medición individual de cada calle."
    )

    faltantes = sorted(
        set(resumen.vialidad) - cubiertas
    )

    if faltantes:

        with st.expander(
            "Vialidades sin correspondencia cartográfica"
        ):
            for via in faltantes:
                st.write(via)
