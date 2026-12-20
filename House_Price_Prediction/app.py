
import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# PAGE SETTINGS
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Machine Learning + Explainable AI using SHAP")


# CREATE DATASET
@st.cache_data
def load_data():

    np.random.seed(42)

    n = 1200

    df = pd.DataFrame({
        "Quality": np.random.randint(4, 11, n),
        "Area": np.random.randint(600, 4400, n),
        "Bedrooms": np.random.randint(1, 7, n),
        "Bathrooms": np.random.randint(1, 5, n),
        "Garage": np.random.randint(0, 4, n),
        "Year": np.random.randint(1960, 2026, n),
        "Floors": np.random.choice(
            [1.0, 1.5, 2.0, 2.5, 3.0], n
        ),
        "Distance": np.round(
            np.random.uniform(0.5, 25, n), 1
        )
    })

    df["Price"] = (
        2500000
        + df["Area"] * 9000
        + df["Quality"] * 250000
        + df["Bedrooms"] * 150000
        + df["Bathrooms"] * 120000
        + df["Garage"] * 100000
        + (df["Year"] - 1960) * 25000
        + df["Floors"] * 100000
        - df["Distance"] * 50000
        + np.random.normal(0, 850000, n)
    )

    df["Price"] = df["Price"].round().astype(int)

    return df


df = load_data()


# FEATURES AND TARGET
X = df.drop("Price", axis=1)
y = df["Price"]


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)


# TRAIN MODEL
@st.cache_resource
def train_model():

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


model = train_model()


# MODEL PERFORMANCE
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


# SIDEBAR
st.sidebar.header("Enter House Details")

quality = st.sidebar.slider("Quality", 1, 10, 7)

area = st.sidebar.number_input(
    "Area (sq.ft)", 400, 5000, 1800
)

bedrooms = st.sidebar.slider("Bedrooms", 1, 6, 3)

bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)

garage = st.sidebar.slider("Garage", 0, 3, 1)

year = st.sidebar.number_input(
    "Year Built", 1960, 2026, 2010
)

floors = st.sidebar.selectbox(
    "Floors", [1.0, 1.5, 2.0, 2.5, 3.0], index=2
)

distance = st.sidebar.number_input(
    "Distance from City (km)", 0.5, 30.0, 8.0
)


# INPUT DATA
input_data = pd.DataFrame({
    "Quality": [quality],
    "Area": [area],
    "Bedrooms": [bedrooms],
    "Bathrooms": [bathrooms],
    "Garage": [garage],
    "Year": [year],
    "Floors": [floors],
    "Distance": [distance]
})


# TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction",
    "Model Performance",
    "Explainable AI",
    "Dataset"
])


# TAB 1: PREDICTION
with tab1:

    st.header("House Price Prediction")

    st.write("Enter house details using the sidebar.")

    if st.button("Predict House Price", type="primary"):

        prediction = model.predict(input_data)[0]

        st.success("Prediction generated successfully!")

        st.metric(
            "Predicted House Price",
            f"₹{prediction:,.0f}"
        )

        st.subheader("House Details")

        st.dataframe(input_data, use_container_width=True)


# TAB 2: MODEL PERFORMANCE
with tab2:

    st.header("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"₹{mae:,.0f}")
    col2.metric("RMSE", f"₹{rmse:,.0f}")
    col3.metric("R² Score", f"{r2:.3f}")

    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(y_test, y_pred, alpha=0.6)

    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--"
    )

    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted House Prices")

    st.pyplot(fig)
    plt.close(fig)


# TAB 3: EXPLAINABLE AI
with tab3:

    st.header("Explainable AI using SHAP")

    st.write(
        "SHAP explains how different house features "
        "affect the predicted house price."
    )

    if st.button("Generate SHAP Explanation"):

        try:

            with st.spinner("Generating SHAP explanation..."):

                explainer = shap.TreeExplainer(model)

                sample_data = X_test.iloc[:100]

                shap_values = explainer.shap_values(
                    sample_data
                )

                st.subheader("Feature Importance")

                plt.figure(figsize=(9, 5))

                shap.summary_plot(
                    shap_values,
                    sample_data,
                    plot_type="bar",
                    show=False
                )

                fig1 = plt.gcf()
                st.pyplot(fig1)
                plt.close(fig1)

                st.subheader("SHAP Summary Plot")

                plt.figure(figsize=(9, 5))

                shap.summary_plot(
                    shap_values,
                    sample_data,
                    show=False
                )

                fig2 = plt.gcf()
                st.pyplot(fig2)
                plt.close(fig2)

                st.subheader("Individual House Explanation")

                individual = input_data

                individual_shap = explainer.shap_values(
                    individual
                )

                explanation = shap.Explanation(
                    values=individual_shap[0],
                    base_values=explainer.expected_value,
                    data=individual.iloc[0].values,
                    feature_names=individual.columns
                )

                plt.figure(figsize=(9, 5))

                shap.plots.waterfall(
                    explanation,
                    max_display=8,
                    show=False
                )

                fig3 = plt.gcf()
                st.pyplot(fig3)
                plt.close(fig3)

                st.success("SHAP explanation generated!")

        except Exception as e:

            st.error("SHAP Error:")
            st.exception(e)


# TAB 4: DATASET
with tab4:

    st.header("House Price Dataset")

    st.write(f"Total Houses: {len(df)}")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe())


# FOOTER
st.markdown("---")

st.caption(
    "AML Project | House Price Prediction using "
    "Random Forest and Explainable AI using SHAP"
)
