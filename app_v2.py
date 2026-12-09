from pathlib import Path
import json
import re
import unicodedata
import html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent

DIAS = [
    "Lunes", "Martes", "Miércoles",
    "Jueves", "Viernes", "Sábado", "Domingo"
]

COLORES = {
    "Fluida": "#27d49b",
    "Moderada": "#f5c451",
    "Lenta": "#fb923c",
    "Congestion estimada": "#f45b69"
}

CATEGORIAS = {
    "C1": "Automóviles",
    "C2": "Microbuses y camionetas",
    "C3": "Autobuses largos",
    "C4": "Camiones unitarios",
    "C5": "Camiones articulados",
    "C6": "Camiones biarticulados"
}

GEO_URL = (
    "https://www.datos.cdmx.gob.mx/es/dataset/"
    "vialidades-de-la-ciudad-de-mexico"
)

st.set_page_config(
    page_title="CDMX | Mobility Analytics",
    page_icon="🚦",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background: #0b1220;
    color: #eaf2fb;
}

[data-testid="stSidebar"] {
    background: #101e30;
    border-right: 1px solid #294057;
}

[data-testid="stHeader"] {
    background: #0b1220;
}

[data-testid="stMetric"] {
    background: #142438;
    padding: 18px;
    border: 1px solid #284058;
    border-radius: 16px;
}

[data-testid="stMetricValue"] {
    color: #7cead7;
    font-weight: 750;
}

[data-testid="stMetricLabel"] {
    color: #c1d0e3;
}

h1, h2, h3 {
    color: #f0f7ff !important;
}

.hero {
    background: linear-gradient(
        115deg, #102e40, #152039 70%
    );
    border: 1px solid #2c5065;
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 22px;
}

.hero small {
    color: #65dfcd;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero h1 {
    font-size: 2.15rem;
    margin-bottom: 8px;
}

.hero p {
    color: #c1d0e3;
}

.tag {
    display: inline-block;
    background: #173e48;
    color: #81e7d4;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    margin-right: 6px;
}

.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data
def cargar_datos():

    analisis = pd.read_csv(
        ROOT / "resultados/analisis_movilidad.tsv",
        sep="\t",
        header=None,
        names=[
            "indicador", "grupo",
            "valor", "registros"
        ]
    )

    velocidad = pd.read_csv(
        ROOT / "datos/velocidad_procesada.csv"
    )

    metricas = pd.read_csv(
        ROOT / "resultados/metricas_v2.csv"
    )

    validacion = pd.read_csv(
        ROOT / "resultados/validacion_modelos_v2.csv"
    )

    predicciones = pd.read_csv(
        ROOT / "resultados/predicciones_v2.csv"
    )

    escenarios = pd.read_csv(
        ROOT / "resultados/escenarios_movilidad.csv"
    )

    return (
        analisis, velocidad, metricas,
        validacion, predicciones, escenarios
    )


try:
    a, v, m, c, p, s = cargar_datos()

except Exception as error:

    st.error("No se pudieron cargar los archivos del proyecto.")
    st.exception(error)
    st.stop()


GANADOR = str(m.iloc[-1]["modelo"])
VIALIDADES = sorted(s["vialidad"].unique())


def encabezado(etiqueta, titulo, descripcion):

    st.markdown(f"""
    <div class="hero">
        <small>{html.escape(etiqueta)}</small>
        <h1>{html.escape(titulo)}</h1>
        <p>{html.escape(descripcion)}</p>
        <span class="tag">INFOVIAL · CDMX</span>
        <span class="tag">Hadoop · Big Data</span>
        <span class="tag">Análisis predictivo</span>
    </div>
    """, unsafe_allow_html=True)


def indicador(nombre):

    return a[
        a["indicador"] == nombre
    ].copy()


def grafica(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#142438",
        plot_bgcolor="#142438",
        font=dict(color="#eaf2fb"),
        margin=dict(l=25, r=25, t=55, b=35),
        hoverlabel=dict(bgcolor="#213951"),
        legend=dict(orientation="h", y=-0.2)
    )

    fig.update_xaxes(gridcolor="#284058")
    fig.update_yaxes(gridcolor="#284058")

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def normalizar(texto):

    texto = unicodedata.normalize(
        "NFKD", str(texto)
    ).encode(
        "ascii", "ignore"
    ).decode().upper()

    texto = re.sub(
        r"[^A-Z0-9]+", " ", texto
    ).strip()

    return re.sub(
        r"^(AVENIDA|AV|CALLE)\s+",
        "",
        texto
    )


def condicion(indice):

    return np.select(
        [
            indice >= 0.8,
            indice >= 0.6,
            indice >= 0.4
        ],
        [
            "Fluida",
            "Moderada",
            "Lenta"
        ],
        default="Congestion estimada"
    )


def geometria_valida(feature):

    geometria = feature.get("geometry") or {}
    tipo = geometria.get("type")
    coordenadas = geometria.get("coordinates", [])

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


def mapa_vialidades(escenario):

    st.subheader("🗺️ Mapa de corredores viales")

    st.caption(
        "Condiciones estimadas por corredor. "
        "No representa tráfico en tiempo real."
    )

    archivo_local = (
        ROOT / "datos/vialidades_cdmx.geojson"
    )

    archivo = st.file_uploader(
        "Cargar cartografía oficial GeoJSON",
        type=["geojson", "json"]
    )

    st.markdown(
        f"[Descargar cartografía de SEMOVI]({GEO_URL})"
    )

    if archivo is None and not archivo_local.exists():

        st.info(
            "Carga el GeoJSON oficial para activar el mapa. "
            "Las predicciones y tablas funcionan sin cartografía."
        )

        return

    try:

        if archivo is not None:
            geo = json.load(archivo)
        else:
            geo = json.loads(
                archivo_local.read_text(
                    encoding="utf-8-sig"
                )
            )

        features = [
            f for f in geo["features"]
            if geometria_valida(f)
        ]

    except Exception as error:

        st.error(f"Error al leer la cartografía: {error}")
        return

    if not features:

        st.warning(
            "No se encontraron geometrías lineales "
            "válidas de CDMX en WGS84 (EPSG:4326)."
        )

        return

    campos = sorted({
        clave
        for f in features
        for clave, valor in (
            f.get("properties") or {}
        ).items()
        if isinstance(valor, str)
    })

    if not campos:
        st.warning("No se encontraron nombres de vialidades.")
        return

    nombres = {
        normalizar(nombre): nombre
        for nombre in VIALIDADES
    }

    puntuaciones = {
        campo: len({
            normalizar(
                (f.get("properties") or {}).get(campo, "")
            )
            for f in features
        } & set(nombres))
        for campo in campos
    }

    campo = st.selectbox(
        "Campo con el nombre de la vialidad",
        campos,
        index=campos.index(
            max(puntuaciones, key=puntuaciones.get)
        )
    )

    nombres_geo = sorted({
        str((f.get("properties") or {}).get(campo, ""))
        for f in features
        if (f.get("properties") or {}).get(campo)
    })

    coincidencias = pd.DataFrame({
        "vialidad": VIALIDADES,
        "nombre_cartografico": [
            next(
                (
                    nombre for nombre in nombres_geo
                    if normalizar(nombre) == normalizar(via)
                ),
                ""
            )
            for via in VIALIDADES
        ]
    })

    with st.expander("Revisar correspondencias de vialidades"):

        st.caption(
            "Verifica los nombres antes de interpretar el mapa."
        )

        coincidencias = st.data_editor(
            coincidencias,
            hide_index=True,
            disabled=["vialidad"],
            column_config={
                "nombre_cartografico":
                    st.column_config.SelectboxColumn(
                        "Nombre en cartografía",
                        options=[""] + nombres_geo
                    )
            },
            key=f"coincidencias_{campo}"
        )

        st.download_button(
            "Descargar correspondencias",
            coincidencias.to_csv(
                index=False
            ).encode("utf-8"),
            "correspondencias_vialidades.csv",
            "text/csv"
        )

    relaciones = {
        normalizar(fila.nombre_cartografico): fila.vialidad
        for fila in coincidencias.itertuples()
        if fila.nombre_cartografico
    }

    resumen = escenario.groupby("vialidad").agg(
        velocidad=("velocidad_predicha", "mean"),
        indice=("indice_circulacion", "median"),
        tramos=("ubicacion", "size")
    ).reset_index()

    resumen["condicion"] = condicion(resumen["indice"])

    consulta = resumen.set_index(
        "vialidad"
    ).to_dict("index")

    elementos = []

    for feature in features:

        nombre = normalizar(
            (feature.get("properties") or {}).get(campo, "")
        )

        vialidad = relaciones.get(nombre)

        if vialidad not in consulta:
            continue

        datos = consulta[vialidad]

        elementos.append({
            "type": "Feature",
            "geometry": feature["geometry"],
            "properties": {
                "vialidad": vialidad,
                "velocidad": (
                    f"{datos['velocidad']:.2f} km/h"
                ),
                "indice": f"{datos['indice']:.0%}",
                "condicion": datos["condicion"],
                "tramos": int(datos["tramos"]),
                "color": COLORES[datos["condicion"]]
            }
        })

    cubiertas = {
        f["properties"]["vialidad"]
        for f in elementos
    }

    st.metric(
        "Vialidades representadas",
        f"{len(cubiertas)}/{len(resumen)}"
    )

    if not elementos:

        st.warning(
            "No hay coincidencias. Revisa las correspondencias."
        )

        return

    mapa = folium.Map(
        location=[19.42, -99.14],
        zoom_start=11,
        tiles="CartoDB dark_matter",
        control_scale=True
    )

    capa = folium.GeoJson(
        {
            "type": "FeatureCollection",
            "features": elementos
        },
        style_function=lambda f: {
            "color": f["properties"]["color"],
            "weight": 5,
            "opacity": 0.85
        },
        highlight_function=lambda f: {
            "weight": 8
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "vialidad",
                "velocidad",
                "indice",
                "condicion",
                "tramos"
            ],
            aliases=[
                "Vialidad",
                "Velocidad estimada",
                "Índice mediano",
                "Condición",
                "Tramos direccionales"
            ]
        )
    ).add_to(mapa)

    mapa.fit_bounds(capa.get_bounds())

    st_folium(
        mapa,
        height=520,
        use_container_width=True,
        returned_objects=[]
    )

    st.markdown(
        "🟢 Fluida · 🟡 Moderada · "
        "🟠 Lenta · 🔴 Congestión estimada"
    )

    st.caption(
        "Cartografía de referencia: SEMOVI. "
        "Mapa base: OpenStreetMap y CARTO. "
        "Las líneas representan corredores y no "
        "coordenadas verificadas de sensores."
    )


# =================================================
# MENU PRINCIPAL
# =================================================

with st.sidebar:

    st.title("🚦 CDMX Mobility")

    st.markdown("### ANALYTICS")

    st.caption("Cole · Adata · Erik")

    st.divider()

    pagina = st.radio(
        "NAVEGACIÓN",
        [
            "🏙️ Panorama",
            "🗺️ Explorar circulación",
            "🕒 Velocidades históricas",
            "🚘 Aforo vehicular",
            "🧠 Evaluación del modelo",
            "🖥️ Big Data y metodología"
        ]
    )

    st.divider()

    st.markdown("### 📅 Periodos analizados")

    st.write("Velocidad: enero de 2016")
    st.write("Aforo: enero de 2017")

    st.caption(
        "Proyecto final de Big Data. "
        "Hadoop 3.4.0 · HDFS · YARN · MapReduce."
    )


# =================================================
# 1. PANORAMA GENERAL
# =================================================

if pagina == "🏙️ Panorama":

    encabezado(
        "CENTRO DE ANÁLISIS VIAL",
        "Movilidad urbana de la Ciudad de México",
        "Análisis histórico y predicción de la "
        "circulación vehicular mediante Big Data."
    )

    k1, k2, k3, k4 = st.columns(4)

    total = len(v) + indicador(
        "vehiculos_categoria"
    )["registros"].sum()

    k1.metric("📦 Registros procesados", f"{total:,.0f}")
    k2.metric("🛣️ Vialidades", len(VIALIDADES))
    k3.metric("🎯 MAE final", f"{m.iloc[-1].MAE:.2f} km/h")
    k4.metric("🚦 Escenarios", f"{len(s):,}")

    st.subheader("📊 Comportamiento general")

    izquierda, derecha = st.columns([1.3, 1])

    with izquierda:

        horas = indicador("velocidad_hora")
        horas["hora"] = horas["grupo"].astype(int)

        fig = px.area(
            horas.sort_values("hora"),
            x="hora",
            y="valor",
            title="Velocidad histórica por horario",
            labels={
                "hora": "Hora del día",
                "valor": "Velocidad (km/h)"
            },
            color_discrete_sequence=["#44d4bb"]
        )

        grafica(fig)

    with derecha:

        categorias = indicador("vehiculos_categoria")

        categorias["tipo"] = categorias["grupo"].map(
            CATEGORIAS
        )

        fig = px.pie(
            categorias,
            values="valor",
            names="tipo",
            hole=0.65,
            title="Composición vehicular",
            color_discrete_sequence=[
                "#44d4bb", "#38bdf8", "#818cf8",
                "#f5c451", "#fb923c", "#f45b69"
            ]
        )

        grafica(fig)

    st.subheader("🏆 Resultados del entrenamiento")

    st.success(
        f"Modelo seleccionado: {GANADOR}"
    )

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Error absoluto medio",
        f"{m.iloc[-1].MAE:.2f} km/h"
    )

    k2.metric(
        "RMSE",
        f"{m.iloc[-1].RMSE:.2f} km/h"
    )

    k3.metric(
        "R²",
        f"{m.iloc[-1].R2:.4f}"
    )

    st.info(
        "Los datos de velocidad y aforo pertenecen "
        "a periodos diferentes y se analizan por separado."
    )


# =================================================
# 2. MAPA Y PREDICCIONES
# =================================================

elif pagina == "🗺️ Explorar circulación":

    encabezado(
        "SIMULADOR DE ESCENARIOS",
        "¿Cómo se estima la circulación?",
        "Selecciona una vialidad, día y horario "
        "para explorar las condiciones históricas estimadas."
    )

    f1, f2, f3 = st.columns([1, 1, 1.5])

    dia = f1.selectbox(
        "📅 Día de la semana",
        range(7),
        format_func=lambda d: DIAS[d]
    )

    hora = f2.slider(
        "🕐 Hora del día",
        0, 23, 19,
        format="%d:00"
    )

    vialidad = f3.selectbox(
        "🛣️ Vialidad",
        ["Todas"] + VIALIDADES
    )

    escenario = s[
        (s["dia_semana"] == dia) &
        (s["hora"] == hora)
    ].copy()

    if vialidad != "Todas":

        escenario = escenario[
            escenario["vialidad"] == vialidad
        ]

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "📍 Tramos direccionales",
        len(escenario)
    )

    k2.metric(
        "🚗 Velocidad estimada",
        f"{escenario.velocidad_predicha.mean():.1f} km/h"
    )

    k3.metric(
        "🚦 Índice mediano",
        f"{escenario.indice_circulacion.median():.0%}"
    )

    k4.metric(
        "⚠️ Tramos lentos o congestionados",
        int(
            escenario["condicion"].isin([
                "Lenta", "Congestion estimada"
            ]).sum()
        )
    )

    from mapa_cdmx import mostrar_mapa
    mostrar_mapa(escenario)

    izquierda, derecha = st.columns([1, 1.3])

    with izquierda:

        conteos = escenario[
            "condicion"
        ].value_counts().rename_axis(
            "condicion"
        ).reset_index(name="tramos")

        fig = px.pie(
            conteos,
            names="condicion",
            values="tramos",
            color="condicion",
            color_discrete_map=COLORES,
            hole=0.6,
            title="Condiciones de circulación"
        )

        grafica(fig)

    with derecha:

        ranking = escenario.groupby(
            "vialidad"
        )["indice_circulacion"].median().reset_index()

        ranking["indice"] = (
            ranking["indice_circulacion"] * 100
        )

        ranking = ranking.sort_values(
            "indice"
        ).head(12)

        fig = px.bar(
            ranking,
            x="indice",
            y="vialidad",
            orientation="h",
            title="Corredores con menor índice",
            labels={
                "indice": "Índice de circulación (%)",
                "vialidad": ""
            },
            color_discrete_sequence=["#f5c451"]
        )

        fig.update_yaxes(autorange="reversed")

        grafica(fig)

    st.subheader("🔎 Tramos con menor velocidad relativa")

    tabla = escenario.sort_values(
        "indice_circulacion"
    ).copy()

    tabla["indice (%)"] = (
        tabla["indice_circulacion"] * 100
    ).round(2)

    st.dataframe(
        tabla[[
            "vialidad",
            "ubicacion",
            "sentido",
            "velocidad_predicha",
            "velocidad_referencia",
            "indice (%)",
            "condicion"
        ]],
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Descargar escenario",
        escenario.to_csv(index=False).encode("utf-8"),
        "escenario_movilidad.csv",
        "text/csv"
    )

    st.caption(
        "El índice compara la velocidad estimada con "
        "el percentil 85 histórico del tramo. "
        "No mide directamente la ocupación vial."
    )

    st.divider()

    st.subheader("📍 Predicción de un tramo específico")

    via = st.selectbox(
        "Vialidad del tramo",
        sorted(escenario["vialidad"].unique())
    )

    seleccion = escenario[
        escenario["vialidad"] == via
    ]

    tramo = st.selectbox(
        "Ubicación",
        sorted(seleccion["ubicacion"].unique())
    )

    seleccion = seleccion[
        seleccion["ubicacion"] == tramo
    ]

    sentido = st.selectbox(
        "Sentido",
        sorted(seleccion["sentido"].unique())
    )

    registro = seleccion[
        seleccion["sentido"] == sentido
    ].iloc[0]

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Velocidad predicha",
        f"{registro.velocidad_predicha:.2f} km/h"
    )

    k2.metric(
        "Velocidad de referencia",
        f"{registro.velocidad_referencia:.2f} km/h"
    )

    k3.metric(
        "Condición estimada",
        registro.condicion.replace(
            "Congestion", "Congestión"
        )
    )

    perfil = s[
        (s["vialidad"] == via) &
        (s["ubicacion"] == tramo) &
        (s["sentido"] == sentido) &
        (s["dia_semana"] == dia)
    ].sort_values("hora")

    fig = px.line(
        perfil,
        x="hora",
        y="velocidad_predicha",
        markers=True,
        title="Velocidad estimada durante el día",
        labels={
            "hora": "Hora",
            "velocidad_predicha": "km/h"
        },
        color_discrete_sequence=["#44d4bb"]
    )

    fig.add_hline(
        y=registro.velocidad_referencia,
        line_dash="dash",
        line_color="#f5c451",
        annotation_text="Referencia P85"
    )

    grafica(fig)


# =================================================
# 3. VELOCIDADES HISTORICAS
# =================================================

elif pagina == "🕒 Velocidades históricas":

    encabezado(
        "ENERO 2016",
        "Velocidad y comportamiento temporal",
        "Explora los patrones de circulación por "
        "vialidad, horario y día de la semana."
    )

    via = st.selectbox(
        "Seleccionar vialidad",
        ["Todas"] + sorted(v["vialidad"].unique())
    )

    datos = v.copy()

    if via != "Todas":
        datos = datos[datos["vialidad"] == via]

    k1, k2, k3 = st.columns(3)

    k1.metric("Registros válidos", f"{len(datos):,}")
    k2.metric(
        "Velocidad promedio",
        f"{datos.velocidad.mean():.2f} km/h"
    )
    k3.metric(
        "Mediana",
        f"{datos.velocidad.median():.2f} km/h"
    )

    st.subheader("🔥 Mapa de calor semanal")

    calor = datos.pivot_table(
        index="dia_semana",
        columns="hora",
        values="velocidad",
        aggfunc="mean"
    ).reindex(
        index=range(7),
        columns=range(24)
    )

    fig = px.imshow(
        calor,
        aspect="auto",
        x=list(range(24)),
        y=DIAS,
        color_continuous_scale=[
            "#f45b69",
            "#f5c451",
            "#44d4bb"
        ],
        labels={
            "x": "Hora",
            "y": "Día",
            "color": "km/h"
        },
        title="Velocidad promedio por día y hora"
    )

    grafica(fig)

    izquierda, derecha = st.columns(2)

    with izquierda:

        horas = datos.groupby(
            "hora", as_index=False
        )["velocidad"].mean()

        fig = px.line(
            horas,
            x="hora",
            y="velocidad",
            markers=True,
            title="Perfil horario",
            color_discrete_sequence=["#44d4bb"]
        )

        grafica(fig)

    with derecha:

        fig = px.histogram(
            datos,
            x="velocidad",
            nbins=45,
            title="Distribución de velocidades",
            color_discrete_sequence=["#38bdf8"]
        )

        grafica(fig)

    ranking = v.groupby(
        "vialidad", as_index=False
    )["velocidad"].mean().sort_values("velocidad")

    fig = px.bar(
        ranking,
        x="velocidad",
        y="vialidad",
        orientation="h",
        title="Velocidad promedio por vialidad",
        color_discrete_sequence=["#44d4bb"],
        labels={"velocidad": "km/h", "vialidad": ""}
    )

    fig.update_layout(height=780)
    fig.update_yaxes(autorange="reversed")

    grafica(fig)


# =================================================
# 4. AFORO VEHICULAR
# =================================================

elif pagina == "🚘 Aforo vehicular":

    encabezado(
        "ENERO 2017",
        "Flujo y composición vehicular",
        "Identificación de horarios, categorías y "
        "vialidades con mayores conteos acumulados."
    )

    categorias = indicador("vehiculos_categoria")

    categorias["tipo"] = categorias["grupo"].map(
        CATEGORIAS
    )

    horas = indicador("vehiculos_hora")
    horas["hora"] = horas["grupo"].astype(int)

    vias = indicador(
        "vehiculos_vialidad"
    ).sort_values("valor", ascending=False)

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Conteos acumulados",
        f"{categorias.valor.sum():,.0f}"
    )

    k2.metric(
        "Hora con mayor aforo",
        f"{int(horas.loc[horas.valor.idxmax(), 'hora']):02}:00"
    )

    k3.metric(
        "Categoría predominante",
        categorias.loc[categorias.valor.idxmax(), "tipo"]
    )

    izquierda, derecha = st.columns(2)

    with izquierda:

        fig = px.pie(
            categorias,
            values="valor",
            names="tipo",
            hole=0.6,
            title="Composición por tipo de vehículo",
            color_discrete_sequence=[
                "#44d4bb", "#38bdf8", "#818cf8",
                "#f5c451", "#fb923c", "#f45b69"
            ]
        )

        grafica(fig)

    with derecha:

        fig = px.area(
            horas.sort_values("hora"),
            x="hora",
            y="valor",
            title="Aforo acumulado por hora",
            labels={"valor": "Conteos", "hora": "Hora"},
            color_discrete_sequence=["#38bdf8"]
        )

        grafica(fig)

    fig = px.bar(
        vias,
        x="valor",
        y="grupo",
        orientation="h",
        title="Vialidades con mayor flujo acumulado",
        labels={
            "valor": "Conteos acumulados",
            "grupo": ""
        },
        color_discrete_sequence=["#44d4bb"]
    )

    fig.update_layout(height=780)
    fig.update_yaxes(autorange="reversed")

    grafica(fig)

    st.caption(
        "Los conteos no representan vehículos únicos. "
        "Las vialidades con más puntos de medición "
        "pueden acumular más registros."
    )


# =================================================
# 5. MODELO Y EVALUACION
# =================================================

elif pagina == "🧠 Evaluación del modelo":

    encabezado(
        "MACHINE LEARNING",
        "Evaluación del modelo predictivo",
        "Comparación de Random Forest, CatBoost "
        "y perfiles históricos de circulación."
    )

    nuevo = m.iloc[-1]

    anterior = m[
        m["modelo"] == "Random Forest"
    ].iloc[0]

    mejora_mae = 100 * (
        1 - nuevo.MAE / anterior.MAE
    )

    mejora_rmse = 100 * (
        1 - nuevo.RMSE / anterior.RMSE
    )

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "MAE",
        f"{nuevo.MAE:.2f} km/h",
        f"-{mejora_mae:.2f}%",
        delta_color="inverse"
    )

    k2.metric(
        "RMSE",
        f"{nuevo.RMSE:.2f} km/h",
        f"-{mejora_rmse:.2f}%",
        delta_color="inverse"
    )

    k3.metric(
        "R²",
        f"{nuevo.R2:.4f}",
        f"+{nuevo.R2-anterior.R2:.4f}"
    )

    st.success(
        f"🏆 Modelo de menor MAE en validación: {GANADOR}"
    )

    izquierda, derecha = st.columns(2)

    with izquierda:

        fig = px.bar(
            m,
            x="modelo",
            y=["MAE", "RMSE"],
            barmode="group",
            title="Comparación de errores en prueba",
            color_discrete_sequence=["#44d4bb", "#38bdf8"]
        )

        grafica(fig)

    with derecha:

        fig = px.bar(
            c.sort_values("MAE"),
            x="MAE",
            y="modelo",
            orientation="h",
            title="Comparación en validación",
            color_discrete_sequence=["#44d4bb"]
        )

        fig.update_yaxes(autorange="reversed")

        grafica(fig)

    izquierda, derecha = st.columns(2)

    with izquierda:

        muestra = p.sample(
            min(6000, len(p)),
            random_state=42
        )

        fig = px.scatter(
            muestra,
            x="velocidad_real",
            y="velocidad_predicha",
            opacity=0.25,
            title="Velocidad real vs. predicha",
            color_discrete_sequence=["#44d4bb"]
        )

        fig.add_trace(go.Scatter(
            x=[0, 150],
            y=[0, 150],
            mode="lines",
            name="Predicción perfecta",
            line=dict(
                color="#f5c451",
                dash="dash"
            )
        ))

        grafica(fig)

    with derecha:

        fig = px.histogram(
            p,
            x="error_absoluto",
            nbins=50,
            title="Distribución del error absoluto",
            color_discrete_sequence=["#38bdf8"]
        )

        grafica(fig)

    st.subheader("📋 Métricas finales")

    st.dataframe(
        m,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "El modelo fue seleccionado con registros del "
        "19 al 24 de enero y evaluado del 25 al 31. "
        "R² representa variabilidad explicada, "
        "no un porcentaje de aciertos."
    )

    st.caption(
        "La semana de prueba también se utilizó "
        "para evaluar la primera versión. "
        "La comparación es retrospectiva."
    )


# =================================================
# 6. INFRAESTRUCTURA BIG DATA
# =================================================

elif pagina == "🖥️ Big Data y metodología":

    encabezado(
        "PROCESAMIENTO DISTRIBUIDO",
        "Arquitectura del clúster Hadoop",
        "Integración de tres computadoras para "
        "almacenamiento y procesamiento de información."
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Computadoras", "3")
    k2.metric("DataNodes", "2")
    k3.metric("NodeManagers", "2")
    k4.metric("Datos originales", "158.31 MB")

    st.subheader("Arquitectura del sistema")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        bgcolor="#142438";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#173e48",
            fontcolor="white",
            color="#44d4bb"
        ];

        edge [color="#83a8bf"];

        CSV [label="Datos abiertos CDMX"];
        Cole [label="Cole: NameNode y ResourceManager"];
        Adata [label="Adata: DataNode y NodeManager"];
        Erik [label="Erik: DataNode y NodeManager"];
        MR [label="MapReduce: limpieza y análisis"];
        ML [label="Cole: entrenamiento predictivo"];
        UI [label="Dashboard interactivo"];

        CSV -> Cole;
        Cole -> Adata;
        Cole -> Erik;
        Adata -> MR;
        Erik -> MR;
        MR -> ML;
        MR -> UI;
        ML -> UI;
    }
    """)

    st.subheader("📋 Infraestructura del proyecto")

    equipos = pd.DataFrame({
        "Equipo": ["Cole", "Adata", "Erik"],
        "IP": [
            "10.104.25.51",
            "10.104.25.20",
            "10.104.25.222"
        ],
        "Rol": [
            "Master",
            "Worker 1",
            "Worker 2"
        ],
        "Servicios": [
            "NameNode / ResourceManager",
            "DataNode / NodeManager",
            "DataNode / NodeManager"
        ]
    })

    st.dataframe(
        equipos,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Calidad de datos")

    calidad = pd.DataFrame({
        "Dataset": [
            "Velocidad 2016",
            "Clasificación 2017"
        ],
        "Originales": [255192, 1531152],
        "Conservados": [
            len(v),
            int(indicador("vehiculos_categoria").registros.sum())
        ]
    })

    calidad["Excluidos"] = (
        calidad["Originales"] - calidad["Conservados"]
    )

    st.dataframe(
        calidad,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Metodología")

    st.markdown("""
    1. Ingesta de los datasets originales en HDFS.
    2. Validación distribuida mediante Hadoop Streaming.
    3. Limpieza y transformación de registros.
    4. Análisis exploratorio mediante MapReduce.
    5. Entrenamiento local y validación temporal.
    6. Generación de escenarios predictivos.
    7. Visualización interactiva del proyecto.
    """)

    st.warning(
        "Los resultados corresponden a datos históricos. "
        "El sistema no incorpora accidentes, clima "
        "ni velocidades vehiculares en tiempo real."
    )

st.divider()

st.caption(
    "🚦 CDMX Mobility Analytics | "
    "Proyecto Final de Big Data | "
    "Cole · Adata · Erik | 2026"
)
