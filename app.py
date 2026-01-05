import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="K-Means Clustering App", layout="centered")
st.title("📊 K-Means Clustering")

# Load model bundle
bundle = joblib.load("model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

# Load dataset for visualization
df = pd.read_csv("data/dataset.csv")
df = df[features].dropna()

st.write("Enter values to find cluster:")

input_data = {}

for col in features:
    input_data[col] = st.number_input(
        col,
        value=float(df[col].mean())
    )

input_df = pd.DataFrame([input_data])

# Scale input
scaled_input = scaler.transform(input_df)

if st.button("Predict Cluster"):
    cluster = model.predict(scaled_input)[0]
    st.success(f"🟢 Assigned Cluster: {cluster}")

# -------------------------------
# Cluster visualization (first 2 features)
# -------------------------------
st.subheader("Cluster Visualization")

scaled_all = scaler.transform(df)
clusters = model.predict(scaled_all)

plt.figure(figsize=(6, 4))
plt.scatter(
    scaled_all[:, 0],
    scaled_all[:, 1],
    c=clusters,
    cmap="viridis"
)
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("K-Means Clusters")
st.pyplot(plt)
