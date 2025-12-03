# -*- coding: utf-8 -*-
import geopandas as gpd
import rasterio
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

print("Step 0: Imports done.")

# 1. Define a smaller test area first (Pampanga region)
philippines_bounds = [120.3, 14.8, 121.0, 15.4]  # [minx, miny, maxx, maxy]
resolution_deg = 0.01  # ~1 km

lons = np.arange(philippines_bounds[0], philippines_bounds[2], resolution_deg)
lats = np.arange(philippines_bounds[1], philippines_bounds[3], resolution_deg)

points = [Point(lon, lat) for lon in lons for lat in lats]
grid_gdf = gpd.GeoDataFrame(geometry=points, crs='EPSG:4326')

print(f"Step 1: Grid created with {len(grid_gdf)} points.")
print(grid_gdf.head())

# 2. Elevation and Flow Accumulation
coords_wgs84 = [(p.x, p.y) for p in grid_gdf.geometry]

print("Step 2: Sampling elevation...")
with rasterio.open('philippines_elevation_merged.tif') as elev_src:
    print("  Elevation CRS:", elev_src.crs)
    grid_gdf = grid_gdf.to_crs(elev_src.crs)
    coords = [(p.x, p.y) for p in grid_gdf.geometry]
    grid_gdf['elevation'] = [v[0] for v in elev_src.sample(coords)]
print("  Elevation sample:", grid_gdf['elevation'].head())

print("Step 3: Sampling slope...")
with rasterio.open('philippines_slope_merged.tif') as slope_src:
    grid_gdf['slope'] = [v[0] for v in slope_src.sample(coords)]
print("  Slope sample:", grid_gdf['slope'].head())

# 3. Historical flood frequency / distance
print("Step 4: Loading flood CSV...")
floods_df = pd.read_csv('philippines_floods_complete.csv')

# Robustly detect longitude/latitude column names
fl_lon_col = next((c for c in floods_df.columns if c.lower() in ('lon', 'lng', 'longitude', 'long', 'x')), None)
fl_lat_col = next((c for c in floods_df.columns if c.lower() in ('lat', 'latitude', 'y')), None)
if fl_lon_col is None or fl_lat_col is None:
    # Try <prefix>_x / <prefix>_y patterns
    for c in floods_df.columns:
        if c.lower().endswith('_x'):
            prefix = c[:-2]
            ycol = prefix + '_y'
            if ycol in floods_df.columns:
                fl_lon_col, fl_lat_col = c, ycol
                break
if fl_lon_col is None or fl_lat_col is None:
    raise ValueError(f"Couldn't find lon/lat columns in floods CSV. Columns: {list(floods_df.columns)}")

floods_gdf = gpd.GeoDataFrame(
    floods_df,
    geometry=gpd.points_from_xy(floods_df[fl_lon_col], floods_df[fl_lat_col]),
    crs='EPSG:4326'
).to_crs(grid_gdf.crs)

print("  Flood events:", len(floods_gdf))

# Compute distance to nearest flood event
print("Step 5: Computing distance to nearest flood event...")
flood_index = floods_gdf.sindex

def dist_to_flood(point):
    idxs = flood_index.nearest(point, return_all=False)
    geom_idx = idxs[1][0]
    return floods_gdf.geometry.iloc[geom_idx].distance(point)

grid_gdf['dist_to_flood'] = grid_gdf.geometry.apply(dist_to_flood)
print("  dist_to_flood sample:", grid_gdf['dist_to_flood'].head())

# Turn distance into probability: closer to floods => higher probability
# Example: prob = exp(-d / scale), where scale ~ 20 km (20000 m)
scale_m = 20000.0
grid_gdf['flood_probability'] = np.exp(-grid_gdf['dist_to_flood'] / scale_m)

print("  flood_probability stats (raw):", grid_gdf['flood_probability'].describe())

# 4. Distance to nearest road (approximate, with spatial index)
print("Step 6: Loading roads...")
roads_gdf = gpd.read_file('philippines-251202-free.shp/gis_osm_roads_free_1.shp')
roads_gdf = roads_gdf.to_crs(grid_gdf.crs)
print("  Roads loaded:", len(roads_gdf))

print("Step 7: Building spatial index for roads...")
road_index = roads_gdf.sindex

def approx_dist_to_road(point):
    idxs = road_index.nearest(point, return_all=False)
    geom_idx = idxs[1][0]
    return roads_gdf.geometry.iloc[geom_idx].distance(point)

print("Step 8: Computing distance to nearest road (this may take a bit)...")
grid_gdf['dist_to_road'] = grid_gdf.geometry.apply(approx_dist_to_road)
print("  dist_to_road sample:", grid_gdf['dist_to_road'].head())

# 5. Population density
print("Step 9: Sampling population raster...")
with rasterio.open('phl_ppp_2020.tif') as pop_src:
    if grid_gdf.crs != pop_src.crs:
        grid_pop = grid_gdf.to_crs(pop_src.crs)
        coords_pop = [(p.x, p.y) for p in grid_pop.geometry]
    else:
        coords_pop = [(p.x, p.y) for p in grid_gdf.geometry]
    grid_gdf['population'] = [v[0] for v in pop_src.sample(coords_pop)]
print("  Population sample:", grid_gdf['population'].head())

# 6. Distance to landslides
print("Step 10: Loading landslides...")
landslides_df = pd.read_csv('philippines_landslides.csv')

# Robustly detect longitude/latitude column names for landslides
ls_lon_col = next((c for c in landslides_df.columns if c.lower() in ('lon', 'lng', 'longitude', 'long', 'x')), None)
ls_lat_col = next((c for c in landslides_df.columns if c.lower() in ('lat', 'latitude', 'y')), None)
if ls_lon_col is None or ls_lat_col is None:
    for c in landslides_df.columns:
        if c.lower().endswith('_x'):
            prefix = c[:-2]
            ycol = prefix + '_y'
            if ycol in landslides_df.columns:
                ls_lon_col, ls_lat_col = c, ycol
                break
if ls_lon_col is None or ls_lat_col is None:
    raise ValueError(f"Couldn't find lon/lat columns in landslides CSV. Columns: {list(landslides_df.columns)}")

landslides_gdf = gpd.GeoDataFrame(
    landslides_df,
    geometry=gpd.points_from_xy(landslides_df[ls_lon_col], landslides_df[ls_lat_col]),
    crs='EPSG:4326'
).to_crs(grid_gdf.crs)
print("  Landslides loaded:", len(landslides_gdf))

ls_index = landslides_gdf.sindex

def approx_dist_to_landslide(point):
    idxs = ls_index.nearest(point, return_all=False)
    geom_idx = idxs[1][0]
    return landslides_gdf.geometry.iloc[geom_idx].distance(point)

print("Step 11: Computing distance to landslides...")
grid_gdf['dist_to_landslide'] = grid_gdf.geometry.apply(approx_dist_to_landslide)
print("  dist_to_landslide sample:", grid_gdf['dist_to_landslide'].head())

# 7. Depth label: use elevation + slope + flood_probability
print("Step 12: Creating depth labels...")

# Normalize elevation and slope for a simple heuristic
elev = grid_gdf['elevation'].astype(float)
slope_vals = grid_gdf['slope'].astype(float)
prob = grid_gdf['flood_probability']

elev_norm = 1.0 - np.clip(elev / 50.0, 0, 1)          # lower elevation => closer to 1
slope_norm = 1.0 - np.clip(slope_vals / 45.0, 0, 1)   # lower slope => closer to 1 (flatter = more flood prone)

depth_raw = prob * elev_norm * slope_norm * 3.0        # up to ~3m
grid_gdf['estimated_depth_m'] = depth_raw

print("  flood_probability stats:", grid_gdf['flood_probability'].describe())
print("  estimated_depth_m stats:", grid_gdf['estimated_depth_m'].describe())

# 8. Train model
print("Step 13: Preparing data for training...")

feature_cols = [
    'elevation',
    'slope',
    'dist_to_flood',
    'dist_to_road',
    'population',
    'dist_to_landslide'
]

X = grid_gdf[feature_cols].fillna(0)
y_prob = grid_gdf['flood_probability']
y_depth = grid_gdf['estimated_depth_m']

print("  X shape:", X.shape)

X_train, X_test, y_prob_train, y_prob_test = train_test_split(
    X, y_prob, test_size=0.2, random_state=42
)

print("  Train size:", X_train.shape[0], "Test size:", X_test.shape[0])

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Step 14: Training probability model...")
prob_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
prob_model.fit(X_train_scaled, y_prob_train)
print("  Probability model trained.")

print("Step 15: Training depth model...")
depth_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
depth_model.fit(X_train_scaled, y_depth.loc[X_train.index])
print("  Depth model trained.")

r2_prob = prob_model.score(X_test_scaled, y_prob_test)
print(f"Step 16: Probability R² on test set: {r2_prob:.3f}")

# 9. Save predictions
print("Step 17: Generating predictions and saving file...")
X_scaled = scaler.transform(X)
grid_gdf['pred_flood_prob'] = prob_model.predict(X_scaled)
grid_gdf['pred_depth_m'] = depth_model.predict(X_scaled)

grid_gdf[['geometry', 'pred_flood_prob', 'pred_depth_m']].to_file(
    'flood_risk_map.gpkg',
    driver='GPKG'
)

print("Step 18: Done. Saved flood_risk_map.gpkg.")
