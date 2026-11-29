
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

import pandas as pd
import numpy as np
import joblib
import os

from math import radians, sin, cos, sqrt, atan2


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="Landslide Prediction API",
    description="Location-based landslide susceptibility prediction",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 2. LOAD CSV AND MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "landslide_modelling_dataset_12409.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "rf_landslide_model.pkl"
)

df = pd.read_csv(CSV_PATH)

# Your notebook saves the model using joblib.dump().
# Therefore, load it using joblib.load(), not pickle.load().

model = joblib.load(MODEL_PATH)


# ==========================================
# 3. MODEL FEATURES
# ==========================================

FEATURES = [
    'Dist_River_z',
    'FlowAccumulation_z',
    'NDVI_z',
    'Rainfall_z',
    'elevation_m',
    'slope_deg',
    'aspect_sin',
    'aspect_cos',
    'LULC_10',
    'LULC_20',
    'LULC_30',
    'LULC_40',
    'LULC_50',
    'LULC_60',
    'LULC_70',
    'LULC_80',
    'LULC_90',
    'LULC_100'
]

# Verify that the model accepts the expected features.

if getattr(model, "n_features_in_", None) != len(FEATURES):
    raise RuntimeError(
        "Model feature count does not match the expected 18 features."
    )


# ==========================================
# 4. LOCATION REQUEST
# ==========================================

class LocationRequest(BaseModel):

    latitude: float
    longitude: float


# ==========================================
# 5. DISTANCE CALCULATION
# ==========================================

def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371000

    lat1 = radians(lat1)
    lon1 = radians(lon1)

    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2)
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return earth_radius * c


# ==========================================
# 6. FIND NEAREST DATASET LOCATION
# ==========================================

def find_nearest_location(latitude, longitude):

    lat = np.radians(df["latitude"].to_numpy())
    lon = np.radians(df["longitude"].to_numpy())

    selected_lat = radians(latitude)
    selected_lon = radians(longitude)

    dlat = lat - selected_lat
    dlon = lon - selected_lon

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(selected_lat)
        * np.cos(lat)
        * np.sin(dlon / 2) ** 2
    )

    distances = (
        6371000 * 2
        * np.arctan2(
            np.sqrt(a),
            np.sqrt(1 - a)
        )
    )

    nearest_index = np.argmin(distances)

    nearest_distance = float(distances[nearest_index])

    # Avoid making predictions from distant or unrelated
    # dataset coordinates.

    if nearest_distance > 1000:

        raise HTTPException(
            status_code=404,
            detail=(
                "No sufficiently close dataset location found. "
                "Please select a location within 1 km of "
                "a supported dataset coordinate."
            )
        )

    return df.iloc[nearest_index], nearest_distance


# ==========================================
# 7. GET AVAILABLE LOCATIONS
# ==========================================

@app.get("/locations")

def get_locations():

    locations = df[
        ["latitude", "longitude"]
    ].drop_duplicates()

    return {
        "total_locations": len(locations),
        "locations": locations.to_dict(
            orient="records"
        )
    }


# ==========================================
# 8. GET ENVIRONMENTAL FEATURES
# ==========================================

@app.post("/environment")

def get_environment(request: LocationRequest):

    row, distance = find_nearest_location(
        request.latitude,
        request.longitude
    )

    return {

        "selected_location": {
            "latitude": request.latitude,
            "longitude": request.longitude
        },

        "matched_dataset_location": {
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "distance_m": round(distance, 2)
        },

        "environmental_features": {

            feature: float(row[feature])
            for feature in [
                "Dist_River_z",
                "FlowAccumulation_z",
                "NDVI_z",
                "Rainfall_z",
                "elevation_m",
                "slope_deg"
            ]
        },

        "aspect_deg": float(row["aspect_deg"]),

        "lulc_name": str(row["lulc_name"]),

        "data_source": "Existing CSV dataset"
    }


# ==========================================
# 9. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")

def predict_landslide(request: LocationRequest):

    row, distance = find_nearest_location(
        request.latitude,
        request.longitude
    )

    # Create aspect features exactly as in your notebook.

    aspect = np.radians(float(row["aspect_deg"]))

    aspect_sin = np.sin(aspect)
    aspect_cos = np.cos(aspect)

    # Prepare all 18 features.

    input_data = {

        "Dist_River_z": float(row["Dist_River_z"]),

        "FlowAccumulation_z": float(
            row["FlowAccumulation_z"]
        ),

        "NDVI_z": float(row["NDVI_z"]),

        "Rainfall_z": float(row["Rainfall_z"]),

        "elevation_m": float(row["elevation_m"]),

        "slope_deg": float(row["slope_deg"]),

        "aspect_sin": float(aspect_sin),

        "aspect_cos": float(aspect_cos)
    }

    # Add land-use category features.

    for feature in FEATURES[8:]:

        input_data[feature] = float(row[feature])

    # Ensure exact model feature order.

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # Check for missing or invalid values.

    if not np.isfinite(input_df.to_numpy()).all():

        raise HTTPException(
            status_code=422,
            detail="Environmental features contain invalid values."
        )

    # Random Forest prediction.

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    class_probabilities = {
        str(label): round(float(prob), 4)
        for label, prob in zip(
            model.classes_,
            probabilities
        )
    }

    return {

        "prediction_class": int(prediction),

        "class_probabilities": class_probabilities,

        "matched_location": {
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "distance_m": round(distance, 2)
        },

        "environmental_features": input_data,

        "message": "Prediction generated successfully"
    }


# ==========================================
# 10. HOME ROUTE
# ==========================================

@app.get("/")

def home():

    return {
        "message": "Landslide Prediction API is running"
    }
