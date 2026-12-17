"""Penguin Explorer: the app built step by step in class (final version).

Run:     streamlit run app/app.py
Deploy:  push this folder (app.py, models/, data/, requirements.txt) to GitHub,
         then share.streamlit.io → Create app → entry point app.py.
The models are trained by train_model.py; this app only loads them.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

# ---- Step 1: Getting started: page config, title, text ---------------

st.set_page_config(page_title="Penguin Explorer", page_icon="🐧",
                   layout="wide")

st.title("Penguin Explorer 🐧")
st.write("Explore the Palmer Penguins data, then predict a "
         "penguin's **species** and **body mass**.")
st.markdown("Data: *Palmer Penguins* (Gorman et al., 2014)")

# ---- Step 2: The rerun model: a button, a normal variable and session_state ----

clicks = 0  # normal variable
if "clicks" not in st.session_state:
    st.session_state.clicks = 0  # first run only

if st.sidebar.button("Click me"):  # True on a click
    clicks += 1
    st.session_state.clicks += 1

st.write(f"Normal variable: {clicks} · "
         f"session_state: {st.session_state.clicks}")

# ---- Step 3: Load and display the data -------------------------------

HERE = Path(__file__).parent


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "penguins_size.csv",
                       na_values=".")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

# the four number columns: the charts and the form use them later
NUMERIC = ["culmen_length_mm", "culmen_depth_mm",
           "flipper_length_mm", "body_mass_g"]

# ---- Step 4: Page layout: sidebar filter, a row of columns, tabs -----

with st.sidebar:
    chosen_column = st.selectbox("Numeric column", NUMERIC, index=3)
    species = st.multiselect("Species", df["species"].unique(),
                             default=df["species"].unique())
    view = df[df["species"].isin(species)]
    st.download_button("Download filtered CSV",
                       view.to_csv(index=False),
                       file_name="penguins_filtered.csv",
                       mime="text/csv")

if view.empty:
    st.warning("Select at least one species in the sidebar.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Penguins", len(view))
col2.metric("Species", view["species"].nunique())
col3.metric("Islands", view["island"].nunique())
col4.metric("Missing values", int(view.isna().sum().sum()))

# one tab per chart, plus the two prediction tabs
(tab_bar, tab_hist, tab_box, tab_heatmap, tab_scatter, tab_qq,
 tab_species, tab_mass) = st.tabs(
    ["Bar chart", "Histogram", "Box plot", "Heatmap", "Scatter plot",
     "Q-Q plot", "Predict species", "Predict body mass"])

# ---- Step 5: Charts that explain themselves --------------------------

def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


with tab_bar:
    counts = view["species"].value_counts().reset_index()
    st.plotly_chart(px.bar(counts, x="species", y="count",
                           text="count", color="species"))
    share = view["species"].value_counts(normalize=True)
    explain(why="The target is categorical: counts show imbalance.",
            what=f"{share.idxmax()} is {share.max():.0%} of rows, "
                 f"{share.idxmin()} only {share.min():.0%}.",
            so_what="Use a stratified split; report F1 per class.")

with tab_hist:
    st.plotly_chart(px.histogram(view, x=chosen_column, nbins=30))
    skew = view[chosen_column].skew()
    explain(why="A histogram shows centre, spread and skew.",
            what=f"Skewness = {skew:.2f}.",
            so_what="|skew| < 1: no transformation needed.")

with tab_box:
    st.plotly_chart(px.box(view, x="species", y=chosen_column,
                           color="species", points="all"))
    medians = view.groupby("species")[chosen_column].median()
    explain(why="Box plots compare groups and flag outliers.",
            what=", ".join(f"{name}: median {value:.0f}"
                           for name, value in medians.items()),
            so_what="Clear gaps between species: a useful feature.")

with tab_heatmap:
    corr = view[NUMERIC].corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                              color_continuous_scale="RdBu_r"))
    r = corr.loc["flipper_length_mm", "body_mass_g"]
    explain(why="A heatmap shows all pairwise correlations.",
            what=f"Flipper length vs body mass: r = {r:.2f}.",
            so_what="Flipper length is the key predictor of mass.")

with tab_scatter:
    st.plotly_chart(px.scatter(view, x="flipper_length_mm",
                               y="body_mass_g", color="species",
                               trendline="ols"))
    explain(why="Scatter plot + trend lines check linearity.",
            what="Within each species, mass rises with flippers.",
            so_what="Linear Regression suits body mass.")

with tab_qq:
    fig, ax = plt.subplots(figsize=(6, 4))
    _, (slope, intercept, r) = stats.probplot(
        view[chosen_column].dropna(), dist="norm", plot=ax)
    ax.set_title(f"Q-Q plot of {chosen_column}")
    st.pyplot(fig, width="content")    # keep its 6x4 size
    explain(why="A Q-Q plot compares quantiles with a normal.",
            what=f"Fit to the normal line: r = {r:.3f}.",
            so_what="Matters for linear models, not for trees.")

# ---- Step 6: Load the model, form, validation, prediction ------------

MODELS = HERE / "models"
if not (MODELS / "penguin_species.joblib").exists():
    st.error("No model files in models/. Run train_model.py first.")
    st.stop()


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS / name)


species_model = load_model("penguin_species.joblib")
mass_model = load_model("penguin_mass.joblib")

LABELS = {"culmen_length_mm": "Bill length (mm)",
          "culmen_depth_mm": "Bill depth (mm)",
          "flipper_length_mm": "Flipper length (mm)",
          "body_mass_g": "Body mass (g)"}
ISLANDS = sorted(df["island"].unique())
SEXES = sorted(df["sex"].dropna().unique())


def measurement(container, column):
    return container.number_input(LABELS[column], value=None)


with tab_species:
    with st.form("species_form"):
        left, right = st.columns(2)
        island = left.selectbox("Island", ISLANDS, index=None)
        sex = right.selectbox("Sex", SEXES, index=None)
        bill_length = measurement(left, "culmen_length_mm")
        bill_depth = measurement(right, "culmen_depth_mm")
        flipper = measurement(left, "flipper_length_mm")
        body_mass = measurement(right, "body_mass_g")
        submitted = st.form_submit_button("Predict species")

with tab_species:
    values = {"island": island, "sex": sex,
              "culmen_length_mm": bill_length,
              "culmen_depth_mm": bill_depth,
              "flipper_length_mm": flipper, "body_mass_g": body_mass}
    ready = submitted and None not in values.values()
    if submitted and not ready:
        st.error("Please fill in every field.")

def prepare(values, model):
    """Same steps as train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    return X.reindex(columns=model.feature_names_in_, fill_value=0)


with tab_species:
    if ready:
        X_new = prepare(values, species_model)
        species = species_model.predict(X_new)[0]
        st.success(f"Predicted species: **{species}**")

# ---- Step 7: Body-mass regression tab (final app) --------------------

SPECIES = sorted(df["species"].unique())

with tab_mass:
    with st.form("mass_form"):
        left, middle, right = st.columns(3)
        mass_species = left.selectbox("Species", SPECIES, index=None)
        mass_island = middle.selectbox("Island", ISLANDS, index=None)
        mass_sex = right.selectbox("Sex", SEXES, index=None)
        mass_bill_length = measurement(left, "culmen_length_mm")
        mass_bill_depth = measurement(middle, "culmen_depth_mm")
        mass_flipper = measurement(right, "flipper_length_mm")
        mass_submitted = st.form_submit_button("Estimate body mass")

    values = {"species": mass_species, "island": mass_island,
              "culmen_length_mm": mass_bill_length,
              "culmen_depth_mm": mass_bill_depth,
              "flipper_length_mm": mass_flipper, "sex": mass_sex}
    mass_ready = mass_submitted and None not in values.values()
    if mass_submitted and not mass_ready:
        st.error("Please fill in every field.")
    if mass_ready:
        X_new = prepare(values, mass_model)
        grams = float(mass_model.predict(X_new)[0])
        st.metric("Estimated body mass", f"{grams:,.0f} g")
