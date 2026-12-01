import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="EDA Educación Superior Colombia",
    page_icon="🎓",
    layout="wide",
)

N_MUESTRAS = 100

DEPARTAMENTOS = [
    "Antioquia", "Bogotá D.C.", "Valle del Cauca", "Atlántico", "Santander",
    "Cundinamarca", "Bolívar", "Boyacá", "Nariño", "Caldas",
]
SECTORES = ["Oficial", "Privado"]
NIVELES = ["Técnico", "Tecnológico", "Pregrado", "Especialización", "Maestría", "Doctorado"]

# Costo base por semestre (COP) según nivel de formación
COSTO_BASE = {
    "Técnico": 1_500_000,
    "Tecnológico": 2_000_000,
    "Pregrado": 3_500_000,
    "Especialización": 5_000_000,
    "Maestría": 7_500_000,
    "Doctorado": 10_000_000,
}


@st.cache_data
def generar_datos(semilla: int, n: int = N_MUESTRAS) -> pd.DataFrame:
    """Genera un DataFrame sintético con 5 columnas y n filas."""
    rng = np.random.default_rng(semilla)

    departamento = rng.choice(DEPARTAMENTOS, size=n, p=[0.18, 0.22, 0.12, 0.09, 0.09, 0.07, 0.07, 0.05, 0.06, 0.05])
    sector = rng.choice(SECTORES, size=n, p=[0.45, 0.55])
    nivel = rng.choice(NIVELES, size=n, p=[0.12, 0.15, 0.45, 0.14, 0.11, 0.03])

    # Matriculados: más en pregrado, menos en posgrado
    media_matriculados = {
        "Técnico": 600, "Tecnológico": 800, "Pregrado": 1500,
        "Especialización": 300, "Maestría": 200, "Doctorado": 40,
    }
    matriculados = np.array(
        [max(5, int(rng.normal(media_matriculados[x], media_matriculados[x] * 0.35))) for x in nivel]
    )

    # Valor semestre: depende del nivel y del sector (privado más costoso) + ruido
    factor_sector = np.where(sector == "Privado", 1.8, 0.4)
    base = np.array([COSTO_BASE[x] for x in nivel])
    valor_semestre = (base * factor_sector * rng.normal(1.0, 0.15, size=n)).round(-3).astype(int)

    return pd.DataFrame(
        {
            "Departamento": departamento,
            "Sector": sector,
            "Nivel_Formacion": nivel,
            "Matriculados": matriculados,
            "Valor_Semestre_COP": valor_semestre,
        }
    )


# ---------------------------- Barra lateral ----------------------------
st.sidebar.header("⚙️ Configuración")
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, max_value=10_000, value=42, step=1)
if st.sidebar.button("🎲 Generar nuevos datos"):
    semilla = int(np.random.randint(0, 10_000))
    st.sidebar.info(f"Nueva semilla usada: {semilla}")

df = generar_datos(int(semilla))

st.sidebar.subheader("Filtros")
f_depto = st.sidebar.multiselect("Departamento", DEPARTAMENTOS, default=DEPARTAMENTOS)
f_sector = st.sidebar.multiselect("Sector", SECTORES, default=SECTORES)
f_nivel = st.sidebar.multiselect("Nivel de formación", NIVELES, default=NIVELES)

df_f = df[
    df["Departamento"].isin(f_depto)
    & df["Sector"].isin(f_sector)
    & df["Nivel_Formacion"].isin(f_nivel)
]

# ------------------------------ Encabezado ------------------------------
st.title("🎓 Dashboard EDA: Educación Superior en Colombia")
st.caption(
    "Datos **sintéticos** generados aleatoriamente con fines demostrativos. "
    "No corresponden a cifras oficiales del SNIES ni del Ministerio de Educación."
)

if df_f.empty:
    st.warning("No hay datos con los filtros seleccionados.")
    st.stop()

# -------------------------------- KPIs ---------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Registros", f"{len(df_f)}")
c2.metric("Total matriculados", f"{df_f['Matriculados'].sum():,}")
c3.metric("Matrícula promedio", f"{df_f['Matriculados'].mean():,.0f}")
c4.metric("Valor semestre promedio", f"${df_f['Valor_Semestre_COP'].mean():,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Datos", "📊 Resumen estadístico", "📈 Distribuciones", "🔗 Relaciones"]
)

# ------------------------------- Tab 1 ---------------------------------
with tab1:
    st.subheader("Vista de los datos")
    st.dataframe(df_f, use_container_width=True, height=350)
    st.download_button(
        "⬇️ Descargar CSV",
        df_f.to_csv(index=False).encode("utf-8"),
        file_name="educacion_superior_colombia.csv",
        mime="text/csv",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Forma del dataset:**", df_f.shape)
        st.write("**Valores nulos por columna:**")
        st.dataframe(df_f.isna().sum().rename("Nulos"))
    with col_b:
        st.write("**Tipos de datos:**")
        st.dataframe(df_f.dtypes.astype(str).rename("Tipo"))

# ------------------------------- Tab 2 ---------------------------------
with tab2:
    st.subheader("Estadísticas descriptivas (numéricas)")
    st.dataframe(df_f.describe().T.round(2), use_container_width=True)

    st.subheader("Estadísticas descriptivas (categóricas)")
    st.dataframe(df_f.describe(include="object").T, use_container_width=True)

    st.subheader("Promedios por grupo")
    grupo = st.selectbox("Agrupar por", ["Departamento", "Sector", "Nivel_Formacion"])
    resumen = (
        df_f.groupby(grupo)
        .agg(
            Registros=("Matriculados", "size"),
            Matriculados_Total=("Matriculados", "sum"),
            Matricula_Promedio=("Matriculados", "mean"),
            Valor_Semestre_Promedio=("Valor_Semestre_COP", "mean"),
        )
        .round(0)
        .sort_values("Matriculados_Total", ascending=False)
    )
    st.dataframe(resumen, use_container_width=True)

# ------------------------------- Tab 3 ---------------------------------
with tab3:
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df_f, x="Matriculados", nbins=20, marginal="box",
            title="Distribución de matriculados",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.histogram(
            df_f, x="Valor_Semestre_COP", nbins=20, marginal="box",
            title="Distribución del valor del semestre (COP)",
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        conteo = df_f["Departamento"].value_counts().reset_index()
        conteo.columns = ["Departamento", "Registros"]
        fig = px.bar(conteo, x="Departamento", y="Registros", title="Registros por departamento")
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        conteo = df_f["Nivel_Formacion"].value_counts().reset_index()
        conteo.columns = ["Nivel_Formacion", "Registros"]
        fig = px.pie(conteo, names="Nivel_Formacion", values="Registros", title="Nivel de formación", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------- Tab 4 ---------------------------------
with tab4:
    col5, col6 = st.columns(2)
    with col5:
        fig = px.box(
            df_f, x="Nivel_Formacion", y="Valor_Semestre_COP", color="Sector",
            category_orders={"Nivel_Formacion": NIVELES},
            title="Valor del semestre por nivel y sector",
        )
        st.plotly_chart(fig, use_container_width=True)
    with col6:
        fig = px.scatter(
            df_f, x="Matriculados", y="Valor_Semestre_COP", color="Sector",
            symbol="Nivel_Formacion", hover_data=["Departamento"],
            title="Matriculados vs. valor del semestre",
        )
        st.plotly_chart(fig, use_container_width=True)

    matriz = df_f[["Matriculados", "Valor_Semestre_COP"]].corr().round(2)
    fig = px.imshow(matriz, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Correlación entre variables numéricas")
    st.plotly_chart(fig, use_container_width=True)

    heat = df_f.pivot_table(
        index="Departamento", columns="Nivel_Formacion",
        values="Matriculados", aggfunc="sum", fill_value=0,
    )
    fig = px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                    title="Matriculados: departamento × nivel de formación")
    st.plotly_chart(fig, use_container_width=True)
