import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
df = pd.read_csv("data/dataset.csv")

# -------------------------------
# Select numeric columns only
# -------------------------------
numeric_df = df.select_dtypes(include=["int64", "float64"])

# Drop rows with missing values
numeric_df.dropna(inplace=True)

# -------------------------------
# Scale features
# -------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_df)

# -------------------------------
# Train KMeans
# -------------------------------
kmeans = KMeans(
    n_clusters=3,       # you can change later
    random_state=42,
    n_init=10
)

kmeans.fit(scaled_data)

# -------------------------------
# Save model bundle
# -------------------------------
joblib.dump(
    {
        "model": kmeans,
        "scaler": scaler,
        "features": numeric_df.columns.tolist()
    },
    "model.pkl"
)

print("✅ K-Means clustering model trained successfully")
