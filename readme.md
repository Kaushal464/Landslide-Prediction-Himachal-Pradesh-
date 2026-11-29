# Himachal Pradesh Landslide Prediction

## About the Project

This is a Machine Learning project that predicts the possibility of landslides in different locations of Himachal Pradesh.

The user can select a location on the map, and the system will collect environmental data and use a trained ML model to generate a prediction.

## Project Objectives

- Predict landslide-prone locations.
- Use geographical and environmental data.
- Allow users to select locations on a map.
- Display prediction results through a simple website.

## Technologies Used

- Python
- Machine Learning
- Pandas and NumPy
- Scikit-learn
- Streamlit
- FastAPI
- GIS and Raster Data

## Dataset

The project uses a landslide dataset containing 12,409 records.

Important features include:

- Latitude and Longitude
- Elevation
- Slope
- Aspect
- Rainfall
- NDVI
- Distance from River
- Flow Accumulation
- Land Cover

## How the Project Works

1. User opens the website.
2. User searches for a location or selects it on the map.
3. The system collects environmental data for that location.
4. The ML model analyses the data.
5. The website displays the prediction result.

## Project Structure

```text
landslide-project/
│
├── backend/
│   ├── main.py
│   ├── feature_service.py
│   ├── models/
│   └── data/
│
├── frontend/
│   └── app.py
│
├── requirements.txt
└── README.md
```

## How to Run the Project

**Step 1: Install required libraries**

```bash
pip install -r requirements.txt
```

**Step 2: Run the backend**

```bash
uvicorn backend.main:app --reload
```

**Step 3: Run the frontend**

Open another terminal and run:

```bash
streamlit run frontend/app.py
```

## Project Features

- Location search
- Interactive map
- Environmental data extraction
- Machine Learning prediction
- Simple user interface

## Future Improvements

- Improve prediction accuracy.
- Add more environmental datasets.
- Display landslide-prone areas on a map.
- Deploy the project online.