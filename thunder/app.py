import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="Thunderstorm Prediction System",
    page_icon="⛈",
    layout="wide"
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.title("⛈ Thunderstorm Prediction")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Upload Dataset",
        "Dataset Information",
        "Data Cleaning",
        "EDA",
        "Feature Engineering",
        "Model Training",
        "Prediction"
    ]
)

# ------------------------------------------------
# HOME
# ------------------------------------------------
if page == "Home":

    st.title("⛈ Thunderstorm Prediction System")

    st.write("""
    Welcome to the Thunderstorm Prediction System, a smart weather forecasting application powered by Machine Learning. This project is designed to analyze historical weather data and predict the likelihood of thunderstorms based on key atmospheric conditions such as temperature, humidity, pressure, wind speed, cloud cover, and rainfall. The system follows a complete machine learning workflow, including data preprocessing, exploratory data analysis, feature engineering, model training, evaluation, and prediction. With an intuitive interface built using Streamlit, users can upload datasets, explore weather trends, and generate real-time thunderstorm predictions. The objective of this project is to enhance weather forecasting accuracy and contribute to disaster management, agriculture, and public safety through data-driven decision-making.
    """)

# ------------------------------------------------
# Upload Dataset
# ------------------------------------------------
elif page == "Upload Dataset":

    st.title("📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.success("Dataset Uploaded Successfully!")

        st.session_state["df"] = df

        st.dataframe(df)

# ------------------------------------------------
# Dataset Information
# ------------------------------------------------
elif page == "Dataset Information":

    st.title("📊 Dataset Information")

    if "df" in st.session_state:

        df = st.session_state["df"]

        st.write("Shape :", df.shape)

        st.write("Columns")

        st.write(df.columns.tolist())

        st.write("Data Types")

        st.write(df.dtypes)

        st.write("Summary Statistics")

        st.write(df.describe())

    else:

        st.warning("Please upload dataset first.")

# ------------------------------------------------
# Data Cleaning
# ------------------------------------------------
elif page == "Data Cleaning":

    st.title("🧹 Data Cleaning")

    if "df" in st.session_state:

        df = st.session_state["df"]

        st.write("Missing Values")

        st.write(df.isnull().sum())

        st.write("Duplicate Rows")

        st.write(df.duplicated().sum())

    else:

        st.warning("Please upload dataset first.")

# ------------------------------------------------
# EDA
# ------------------------------------------------
elif page == "EDA":

    st.title("📈 Exploratory Data Analysis")

    if "df" in st.session_state:

        df = st.session_state["df"]

        numeric = df.select_dtypes(include="number").columns

        column = st.selectbox("Select Column", numeric)

        fig, ax = plt.subplots()

        ax.hist(df[column], bins=20)

        ax.set_title(column)

        st.pyplot(fig)

    else:

        st.warning("Please upload dataset first.")

# ------------------------------------------------
# ------------------------------------------------
# Feature Engineering
# ------------------------------------------------
elif page == "Feature Engineering":

    st.title("⚙ Feature Engineering")

    if "df" in st.session_state:

        df = st.session_state["df"].copy()

        st.subheader("Original Dataset")
        st.dataframe(df.head())

        categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

        if categorical_columns:

            st.write("Categorical Columns:")
            st.write(categorical_columns)

            encoder = LabelEncoder()

            for col in categorical_columns:
                df[col] = encoder.fit_transform(df[col].astype(str))

            st.success("✅ Label Encoding Applied Successfully")

        else:
            st.info("No categorical columns found.")

        st.subheader("Encoded Dataset")
        st.dataframe(df.head())

        st.session_state["encoded_df"] = df

    else:
        st.warning("Please upload the dataset first.")
# ------------------------------------------------
# Model Training
# ------------------------------------------------
elif page == "Model Training":

    st.title("🤖 Model Training")

    if "encoded_df" in st.session_state:

        df = st.session_state["encoded_df"]

        target = st.selectbox("Select Target Column", df.columns)

        if st.button("Train Models"):

            # -----------------------------
            # Handle Missing Values
            # -----------------------------
            numeric_cols = df.select_dtypes(include=["number"]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

            categorical_cols = df.select_dtypes(include=["object"]).columns
            for col in categorical_cols:
                df[col] = df[col].fillna(df[col].mode()[0])

            # -----------------------------
            # Features and Target
            # -----------------------------
            X = df.drop(columns=[target])
            y = df[target]

            # -----------------------------
            # Train-Test Split
            # -----------------------------
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            # -----------------------------
            # Models
            # -----------------------------
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Random Forest": RandomForestClassifier(random_state=42)
            }

            results = {}

            best_model = None
            best_accuracy = 0

            for name, model in models.items():

                model.fit(X_train, y_train)

                prediction = model.predict(X_test)

                accuracy = accuracy_score(y_test, prediction)

                results[name] = accuracy

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = model

            # -----------------------------
            # Results
            # -----------------------------
            st.subheader("📊 Model Accuracy")

            result_df = pd.DataFrame({
                "Model": list(results.keys()),
                "Accuracy": list(results.values())
            })

            st.dataframe(result_df)

            st.success(f"🏆 Best Accuracy: {best_accuracy:.2%}")

            # -----------------------------
            # Save Best Model
            # -----------------------------
            joblib.dump(best_model, "thunder_model.pkl")

            st.success("✅ Best Model Saved Successfully!")

            st.session_state["feature_columns"] = X.columns.tolist()

    else:

        st.warning("⚠️ Please perform Feature Engineering first.")# ------------------------------------------------
# Prediction
# ------------------------------------------------
elif page == "Prediction":

    st.title("⚡ Thunderstorm Prediction")

    if os.path.exists("thunder_model.pkl"):

        if "feature_columns" in st.session_state:

            model = joblib.load("thunder_model.pkl")

            feature_columns = st.session_state["feature_columns"]

            st.subheader("Enter Weather Values")

            user_input = {}

            for feature in feature_columns:
                user_input[feature] = st.number_input(feature, value=0.0)

            if st.button("Predict"):

                input_df = pd.DataFrame([user_input])

                prediction = model.predict(input_df)

                if prediction[0] == 1:
                    st.success("⛈ Thunderstorm Expected")
                else:
                    st.success("☀️ No Thunderstorm Expected")

        else:

            st.warning("Please train the model first.")

    else:

        st.warning("Model file not found. Train the model first.")
