import streamlit as st
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="SVR House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- LOAD CSS ---------------- #

def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# ---------------- TITLE ---------------- #

st.markdown("""
<div class="main-title">
    <h1>🏠 Support Vector Regression Dashboard</h1>
    <p>Predict California House Prices using <b>SVR (Support Vector Regression)</b></p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ---------------- #

@st.cache_data
def load_data():

    housing = fetch_california_housing()

    df = pd.DataFrame(
        housing.data,
        columns=housing.feature_names
    )

    df["Price"] = housing.target

    return df

df = load_data()

# ---------------- SIDEBAR ---------------- #

st.sidebar.header("⚙️ Dashboard Settings")

show_data = st.sidebar.checkbox("Show Dataset", True)
show_stats = st.sidebar.checkbox("Show Statistics", True)
show_heatmap = st.sidebar.checkbox("Show Correlation Heatmap", True)

kernel = st.sidebar.selectbox(
    "Select SVR Kernel",
    ["rbf", "linear", "poly", "sigmoid"]
)

test_size = st.sidebar.slider(
    "Test Size",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# ---------------- DATASET ---------------- #

st.markdown("---")

if show_data:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📋 Dataset Preview")

    st.dataframe(df, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

if show_stats:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📊 Dataset Statistics")

    st.dataframe(df.describe(), use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FEATURES & TARGET ---------------- #

x = df.drop("Price", axis=1)
y = df["Price"]

# ---------------- TRAIN TEST SPLIT ---------------- #

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=random_state
)

# ---------------- SCALING ---------------- #

x_scaler = StandardScaler()
y_scaler = StandardScaler()

x_train_scaled = x_scaler.fit_transform(x_train)
x_test_scaled = x_scaler.transform(x_test)

y_train_scaled = y_scaler.fit_transform(
    y_train.values.reshape(-1, 1)
).ravel()

# ---------------- MODEL ---------------- #

model = SVR(
    kernel=kernel
)

model.fit(x_train_scaled, y_train_scaled)

# ---------------- PREDICTION ---------------- #

y_pred_scaled = model.predict(x_test_scaled)

y_pred = y_scaler.inverse_transform(
    y_pred_scaled.reshape(-1, 1)
).ravel()

# ---------------- METRICS ---------------- #

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# ---------------- PERFORMANCE ---------------- #

st.markdown("## 🚀 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("MAE", f"{mae:.2f}")
c2.metric("MSE", f"{mse:.2f}")
c3.metric("RMSE", f"{rmse:.2f}")
c4.metric("R² Score", f"{r2:.2f}")

# ---------------- GRAPHS ---------------- #

st.markdown("---")

col1, col2 = st.columns(2)

with col1:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📉 Median Income vs House Price")

    fig = px.scatter(
        df,
        x="MedInc",
        y="Price",
        color="Price",
        title="House Price Distribution"
    )

    fig.update_layout(height=500)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

with col2:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📌 Actual vs Predicted Prices")

    fig2 = px.scatter(
        x=y_test,
        y=y_pred,
        labels={
            "x": "Actual Price",
            "y": "Predicted Price"
        },
        title="Actual vs Predicted"
    )

    fig2.add_trace(
        go.Scatter(
            x=[y_test.min(), y_test.max()],
            y=[y_test.min(), y_test.max()],
            mode="lines",
            name="Perfect Prediction"
        )
    )

    fig2.update_layout(height=500)

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- HEATMAP ---------------- #

if show_heatmap:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🔥 Correlation Heatmap")

    corr = df.corr()

    fig3, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig3)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- MODEL INFO ---------------- #

st.markdown("---")

st.markdown(f"""
<div class="card">
<h3>🧠 SVR Model Information</h3>

<p><b>Kernel Used:</b> {kernel}</p>

<p>
SVR tries to fit the best regression line while keeping prediction
errors within a certain margin.
</p>

</div>
""", unsafe_allow_html=True)

# ---------------- PREDICTION SECTION ---------------- #

st.markdown("---")

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🏡 Predict House Price")

medinc = st.slider(
    "Median Income",
    float(df["MedInc"].min()),
    float(df["MedInc"].max()),
    3.0
)

houseage = st.slider(
    "House Age",
    float(df["HouseAge"].min()),
    float(df["HouseAge"].max()),
    20.0
)

averooms = st.slider(
    "Average Rooms",
    float(df["AveRooms"].min()),
    float(df["AveRooms"].max()),
    5.0
)

population = st.slider(
    "Population",
    float(df["Population"].min()),
    float(df["Population"].max()),
    1000.0
)

# ---------------- INPUT DATA ---------------- #

input_data = np.zeros((1, x.shape[1]))

feature_names = x.columns.tolist()

input_values = {
    "MedInc": medinc,
    "HouseAge": houseage,
    "AveRooms": averooms,
    "Population": population
}

for i, feature in enumerate(feature_names):

    if feature in input_values:
        input_data[0, i] = input_values[feature]

    else:
        input_data[0, i] = df[feature].mean()

# ---------------- SCALE INPUT ---------------- #

input_scaled = x_scaler.transform(input_data)

# ---------------- PREDICTION ---------------- #

prediction_scaled = model.predict(input_scaled)

prediction = y_scaler.inverse_transform(
    prediction_scaled.reshape(-1, 1)
)[0][0]

# ---------------- RESULT ---------------- #

st.markdown(f"""
<div class="prediction-box">
    🏠 Predicted House Price
    <br><br>
    <b>$ {(prediction * 100000):,.2f}</b>
</div>
""", unsafe_allow_html=True)

st.progress(min(float(prediction / 5), 1.0))

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- DOWNLOAD PREDICTIONS ---------------- #

st.markdown("---")

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📥 Download Predictions")

pred_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

csv = pred_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download CSV",
    data=csv,
    file_name="svr_predictions.csv",
    mime="text/csv"
)

st.markdown('</div>', unsafe_allow_html=True)

