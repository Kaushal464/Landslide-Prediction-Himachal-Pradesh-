import streamlit as st
import requests
import pandas as pd
import folium
from folium.plugins import FastMarkerCluster
from streamlit_folium import st_folium

st.set_page_config(page_title="Landslide Prediction System", page_icon="⛰️", layout="wide")
API_URL = "http://127.0.0.1:8000"

st.title("⛰️ Landslide Prediction System")
st.write("Click a location on the map to retrieve environmental features and predict landslide susceptibility.")
st.divider()

# Check FastAPI connection
try:
    response = requests.get(API_URL + "/", timeout=5)
    response.raise_for_status()
    st.success("FastAPI Backend Connected")
except requests.RequestException:
    st.error("Cannot connect to FastAPI. Start the backend first at " + API_URL)
    st.stop()

# Load the coordinates supplied by the existing /locations endpoint
@st.cache_data(ttl=300)
def get_locations():
    r = requests.get(API_URL + "/locations", timeout=30)
    r.raise_for_status()
    return r.json()["locations"]

try:
    locations = get_locations()
except (requests.RequestException, KeyError, ValueError) as e:
    st.error(f"Could not load dataset locations: {e}")
    st.stop()

points = []
for loc in locations:
    try:
        lat, lon = float(loc["latitude"]), float(loc["longitude"])
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            points.append([lat, lon])
    except (KeyError, TypeError, ValueError):
        continue

if not points:
    st.error("No valid dataset coordinates were returned by FastAPI.")
    st.stop()

st.subheader("📍 Choose a location on the map")
st.caption(
    "Markers show coordinates available in your CSV. Click close to a marker. "
    "FastAPI matches your click to the nearest dataset coordinate within 1 km."
)

center = [sum(p[0] for p in points) / len(points),
          sum(p[1] for p in points) / len(points)]
map_obj = folium.Map(location=center, zoom_start=7, tiles="OpenStreetMap", control_scale=True)
FastMarkerCluster(points).add_to(map_obj)

if "selected_lat" in st.session_state and "selected_lon" in st.session_state:
    folium.Marker(
        [st.session_state["selected_lat"], st.session_state["selected_lon"]],
        tooltip="Selected location",
        popup="Your selected location",
        icon=folium.Icon(color="red", icon="map-marker")
    ).add_to(map_obj)

map_result = st_folium(
    map_obj, height=560, use_container_width=True,
    returned_objects=["last_clicked"], key="landslide_map"
)

# Store the coordinates from the most recent map click
if map_result and map_result.get("last_clicked"):
    click = map_result["last_clicked"]
    lat, lon = float(click["lat"]), float(click["lng"])
    if (st.session_state.get("selected_lat") != lat or
            st.session_state.get("selected_lon") != lon):
        st.session_state["selected_lat"] = lat
        st.session_state["selected_lon"] = lon
        st.session_state.pop("environment", None)
        st.session_state.pop("prediction", None)

if "selected_lat" not in st.session_state:
    st.info("Click near one of the dataset markers to select a location.")
    st.stop()

latitude = st.session_state["selected_lat"]
longitude = st.session_state["selected_lon"]
st.success("Location selected")
c1, c2 = st.columns(2)
c1.metric("Selected latitude", f"{latitude:.6f}")
c2.metric("Selected longitude", f"{longitude:.6f}")

# Retrieve the environmental values from the existing CSV through FastAPI
if st.button("🌍 Get Environmental Data", use_container_width=True):
    try:
        response = requests.post(
            API_URL + "/environment",
            json={"latitude": latitude, "longitude": longitude},
            timeout=30
        )
        response.raise_for_status()
        st.session_state["environment"] = response.json()
        st.session_state.pop("prediction", None)
        st.success("Environmental data retrieved successfully!")
    except requests.HTTPError:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"Environmental data error: {detail}")
    except requests.RequestException as e:
        st.error(f"Environmental data error: {e}")

# Display environmental information
if "environment" in st.session_state:
    env = st.session_state["environment"]
    st.divider()
    st.subheader("🌿 Environmental Information")
    st.caption("Source: Existing landslide CSV dataset")
    st.write("Matched dataset location:")
    st.json(env["matched_dataset_location"])

    features = env["environmental_features"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rainfall Z-score", round(features["Rainfall_z"], 3))
    c2.metric("NDVI Z-score", round(features["NDVI_z"], 3))
    c3.metric("Elevation (m)", round(features["elevation_m"], 2))
    c4, c5, c6 = st.columns(3)
    c4.metric("Slope (degrees)", round(features["slope_deg"], 2))
    c5.metric("River Distance Z-score", round(features["Dist_River_z"], 3))
    c6.metric("Flow Accumulation Z-score", round(features["FlowAccumulation_z"], 3))
    st.write("Land Use Category:", env["lulc_name"])

    st.divider()
    st.subheader("🤖 Landslide Prediction")
    if st.button("Predict Landslide", type="primary", use_container_width=True):
        try:
            response = requests.post(
                API_URL + "/predict",
                json={"latitude": latitude, "longitude": longitude},
                timeout=30
            )
            response.raise_for_status()
            st.session_state["prediction"] = response.json()
        except requests.HTTPError:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            st.error(f"Prediction failed: {detail}")
        except requests.RequestException as e:
            st.error(f"Prediction failed: {e}")

# Display prediction result
if "prediction" in st.session_state:
    result = st.session_state["prediction"]
    st.divider()
    st.subheader("📊 Prediction Result")
    st.metric("Predicted Class", result["prediction_class"])
    st.info(
        "These are model class probabilities, not independently calibrated real-world "
        "risk probabilities. Confirm the meaning of class 0 and class 1 in your dataset "
        "before interpreting them as landslide or non-landslide."
    )
    probabilities = result["class_probabilities"]
    probability_df = pd.DataFrame({
        "Class": list(probabilities.keys()),
        "Probability (%)": [v * 100 for v in probabilities.values()]
    })
    st.write("### Class Probabilities")
    st.bar_chart(probability_df.set_index("Class"))
    st.write("### Environmental Features Used")
    st.dataframe(pd.DataFrame([result["environmental_features"]]), use_container_width=True)
    st.caption(
        "This result uses the nearest matching record in the training dataset. "
        "It is a susceptibility-model output, not an emergency warning."
    )
