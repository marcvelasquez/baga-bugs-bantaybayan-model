# BantayBayan: Flood Risk Prediction Model

This repository contains the machine learning pipeline for the BantayBayan project, a flood risk assessment system for the Philippines. The model predicts flood probability and estimated flood depth using a variety of topographical, hydrological, and anthropogenic features.

## 🚀 Overview

The model utilizes a Random Forest Regressor to analyze spatial data and provide granular risk assessments. It is designed to be integrated into the BantayBayan mobile application, enabling offline risk mapping and real-time alerts.

### Key Features

- **Flood Probability Prediction**: Estimates the likelihood of flooding at a given coordinate
- **Flood Depth Estimation**: Predicts potential flood depth in meters based on terrain and historical data
- **Multi-Source Data Integration**: Combines elevation, slope, flow accumulation, road proximity, population density, and landslide history

## 🛠️ Installation

Ensure you have the `uv` Python version installer in your system. You can install the required dependencies using the provided `requirements.txt`:

```
uv install -r requirements.txt
```

### Core Dependencies

- **geopandas & shapely**: For spatial data processing
- **rasterio**: For handling satellite imagery and DEM (Digital Elevation Model) files
- **scikit-learn**: For the Random Forest modeling and preprocessing
- **pandas & numpy**: For data manipulation

## 📂 Repository Structure

- `main.py`: The primary training script. It handles data sampling, feature extraction, model training, and evaluation
- `main.ipynb`: A Jupyter Notebook version of the pipeline for interactive exploration and prototyping
- `merge.py`: A utility script used to mosaic and merge multiple GeoTIFF tiles (elevation, slope, flow accumulation) into single national or regional rasters
- `requirements.txt`: List of Python packages required to run the project

## 📊 The Model Pipeline

### 1. Feature Engineering

The model extracts the following features for its training grid:

- **Terrain**: Elevation and Slope (from NASADEM/GEE)
- **Hydrology**: Flow accumulation (proximity to rivers/waterways)
- **Anthropogenic**: Distance to the nearest road and population density
- **Hazards**: Distance to historical landslide locations

### 2. Training Data

The labels are derived from real-world datasets:

- **Flood Frequency**: Historical flood frequency maps exported from Google Earth Engine (GEE)
- **Flood Depth Proxy**: Depth proxies generated from historical severity and terrain analysis

### 3. Performance

The current model uses a `RandomForestRegressor` with 200 estimators. It outputs the following files upon completion:

- `flood_probability_model.pkl`
- `flood_depth_model.pkl`
- `feature_scaler.pkl`

Said files are also available in the Release secotion of this repository.

## 🗺️ Output & Integration

The training script generates a `flood_risk_map.gpkg` (GeoPackage). This file can be rasterized or converted into vector tiles for use in the BantayBayan Flutter mobile app, providing users with high-resolution offline risk maps.
