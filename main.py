# -*- coding: utf-8 -*-
"""
BantayBayan Flood Risk Model Training
Uses real satellite-derived flood data from GLOBAL_FLOOD_DB
"""
import geopandas as gpd
import rasterio
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

print("=" * 60)
print("BANTAYBAYAN FLOOD RISK MODEL TRAINING")
print("=" * 60)
print("\nStep 0: Imports complete.")

# 1. Define training area (Pampanga test region)
philippines_bounds = [120.3, 14.8, 121.0, 15.4]  # [minx, miny, maxx, maxy]
resolution_deg = 0.01  # ~1 km

lons = np.arange(philippines_bounds[0], philippines_bounds[2], resolution_deg)
lats = np.arange(philippines_bounds[1], philippines_bounds[3], resolution_deg)

points = [Point(lon, lat) for lon in lons for lat in lats]
grid_gdf = gpd.GeoDataFrame(geometry=points, crs='EPSG:4326')

print(f"\nStep 1: Training grid created")
print(f"  → {len(grid_gdf):,} prediction points")
print(f"  → Resolution: ~{resolution_deg * 111:.1f} km")

# 2. Sample terrain features (elevation and slope)
print("\nStep 2: Extracting elevation features...")
with rasterio.open('philippines_elevation_merged.tif') as elev_src:
    print(f"  → Elevation CRS: {elev_src.crs}")
    grid_gdf = grid_gdf.to_crs(elev_src.crs)
    coords = [(p.x, p.y) for p in grid_gdf.geometry]
    grid_gdf['elevation'] = [v[0] for v in elev_src.sample(coords)]
    
print(f"  → Elevation range: {grid_gdf['elevation'].min():.1f}m to {grid_gdf['elevation'].max():.1f}m")

print("\nStep 3: Extracting slope features...")
with rasterio.open('philippines_slope_merged.tif') as slope_src:
    grid_gdf['slope'] = [v[0] for v in slope_src.sample(coords)]
    
print(f"  → Slope range: {grid_gdf['slope'].min():.1f}° to {grid_gdf['slope'].max():.1f}°")

# 3. Sample hydrological features
print("\nStep 4: Extracting flow accumulation...")
with rasterio.open('pampanga_flow_accumulation.tif') as flow_src:
    grid_gdf['flow_accumulation'] = [v[0] for v in flow_src.sample(coords)]
    
print(f"  → Flow accumulation max: {grid_gdf['flow_accumulation'].max():.0f}")

# 4. Sample REAL flood frequency labels from GEE
print("\nStep 5: Loading REAL flood frequency from GEE export...")
with rasterio.open('pampanga_flood_frequency.tif') as freq_src:
    if grid_gdf.crs != freq_src.crs:
        grid_temp = grid_gdf.to_crs(freq_src.crs)
        coords_freq = [(p.x, p.y) for p in grid_temp.geometry]
    else:
        coords_freq = coords
    grid_gdf['flood_probability'] = [v[0] if not np.isnan(v[0]) else 0.0 
                                      for v in freq_src.sample(coords_freq)]

print(f"  → Flood probability range: {grid_gdf['flood_probability'].min():.4f} to {grid_gdf['flood_probability'].max():.4f}")
print(f"  → Mean flood risk: {grid_gdf['flood_probability'].mean():.4f}")
print(f"  → High-risk points (>0.3): {(grid_gdf['flood_probability'] > 0.3).sum()}")

# 5. Sample REAL depth proxy labels from GEE
print("\nStep 6: Loading REAL depth proxy from GEE export...")
with rasterio.open('pampanga_flood_depth_proxy.tif') as depth_src:
    if grid_gdf.crs != depth_src.crs:
        grid_temp = grid_gdf.to_crs(depth_src.crs)
        coords_depth = [(p.x, p.y) for p in grid_temp.geometry]
    else:
        coords_depth = coords
    grid_gdf['estimated_depth_m'] = [v[0] if not np.isnan(v[0]) else 0.0 
                                      for v in depth_src.sample(coords_depth)]

print(f"  → Depth range: {grid_gdf['estimated_depth_m'].min():.2f}m to {grid_gdf['estimated_depth_m'].max():.2f}m")
print(f"  → Mean depth: {grid_gdf['estimated_depth_m'].mean():.2f}m")

# 6. Distance to nearest road
print("\nStep 7: Computing road proximity...")
roads_gdf = gpd.read_file('philippines-251202-free.shp/gis_osm_roads_free_1.shp')
roads_gdf = roads_gdf.to_crs(grid_gdf.crs)
print(f"  → Roads loaded: {len(roads_gdf):,}")

road_index = roads_gdf.sindex

def approx_dist_to_road(point):
    idxs = road_index.nearest(point, return_all=False)
    geom_idx = idxs[1][0]
    return roads_gdf.geometry.iloc[geom_idx].distance(point)

print("  → Computing distances (may take 1-2 minutes)...")
grid_gdf['dist_to_road'] = grid_gdf.geometry.apply(approx_dist_to_road)
print(f"  → Median distance to road: {grid_gdf['dist_to_road'].median():.0f}m")

# 7. Population density
print("\nStep 8: Sampling population data...")
with rasterio.open('phl_ppp_2020.tif') as pop_src:
    if grid_gdf.crs != pop_src.crs:
        grid_pop = grid_gdf.to_crs(pop_src.crs)
        coords_pop = [(p.x, p.y) for p in grid_pop.geometry]
    else:
        coords_pop = coords
    grid_gdf['population'] = [v[0] if not np.isnan(v[0]) else 0.0 
                               for v in pop_src.sample(coords_pop)]

print(f"  → Population range: {grid_gdf['population'].min():.1f} to {grid_gdf['population'].max():.1f}")
print(f"  → High-density points (>100/ha): {(grid_gdf['population'] > 100).sum()}")

# 8. Distance to landslides
print("\nStep 9: Computing landslide proximity...")
landslides_df = pd.read_csv('philippines_landslides.csv')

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

landslides_gdf = gpd.GeoDataFrame(
    landslides_df,
    geometry=gpd.points_from_xy(landslides_df[ls_lon_col], landslides_df[ls_lat_col]),
    crs='EPSG:4326'
).to_crs(grid_gdf.crs)

print(f"  → Landslides loaded: {len(landslides_gdf)}")

ls_index = landslides_gdf.sindex

def approx_dist_to_landslide(point):
    idxs = ls_index.nearest(point, return_all=False)
    geom_idx = idxs[1][0]
    return landslides_gdf.geometry.iloc[geom_idx].distance(point)

grid_gdf['dist_to_landslide'] = grid_gdf.geometry.apply(approx_dist_to_landslide)
print(f"  → Median distance to landslide: {grid_gdf['dist_to_landslide'].median():.0f}m")

# 9. Prepare training data
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

feature_cols = [
    'elevation',
    'slope',
    'flow_accumulation',
    'dist_to_road',
    'population',
    'dist_to_landslide'
]

X = grid_gdf[feature_cols].fillna(0)
y_prob = grid_gdf['flood_probability']
y_depth = grid_gdf['estimated_depth_m']

print(f"\nStep 10: Data prepared for training")
print(f"  → Features: {len(feature_cols)}")
print(f"  → Training samples: {len(X):,}")
print(f"  → Features: {', '.join(feature_cols)}")

# Train/test split
X_train, X_test, y_prob_train, y_prob_test, y_depth_train, y_depth_test = train_test_split(
    X, y_prob, y_depth, test_size=0.2, random_state=42
)

print(f"\nStep 11: Data split complete")
print(f"  → Training set: {len(X_train):,} samples")
print(f"  → Test set: {len(X_test):,} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train probability model
print(f"\nStep 12: Training flood probability model...")
prob_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
prob_model.fit(X_train_scaled, y_prob_train)

r2_prob = prob_model.score(X_test_scaled, y_prob_test)
print(f"  ✓ Probability model R² on test set: {r2_prob:.4f}")

# Train depth model
print(f"\nStep 13: Training flood depth model...")
depth_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
depth_model.fit(X_train_scaled, y_depth_train)

r2_depth = depth_model.score(X_test_scaled, y_depth_test)
print(f"  ✓ Depth model R² on test set: {r2_depth:.4f}")

# Feature importance
print(f"\nStep 14: Feature importance analysis")
print("\nFlood Probability Model:")
prob_importance = sorted(zip(feature_cols, prob_model.feature_importances_), 
                         key=lambda x: x[1], reverse=True)
for feat, imp in prob_importance:
    print(f"  {feat:25s} {imp:6.3f} {'█' * int(imp * 50)}")

print("\nFlood Depth Model:")
depth_importance = sorted(zip(feature_cols, depth_model.feature_importances_), 
                          key=lambda x: x[1], reverse=True)
for feat, imp in depth_importance:
    print(f"  {feat:25s} {imp:6.3f} {'█' * int(imp * 50)}")

# Generate predictions
print(f"\nStep 15: Generating predictions for entire grid...")
X_scaled = scaler.transform(X)
grid_gdf['pred_flood_prob'] = prob_model.predict(X_scaled)
grid_gdf['pred_depth_m'] = depth_model.predict(X_scaled)

# Save outputs
print(f"\nStep 16: Saving outputs...")

# Save risk map
output_cols = ['geometry', 'pred_flood_prob', 'pred_depth_m', 
               'elevation', 'population']
grid_gdf[output_cols].to_file('flood_risk_map.gpkg', driver='GPKG')
print("  ✓ Saved: flood_risk_map.gpkg")

# Save models
joblib.dump(prob_model, 'flood_probability_model.pkl')
joblib.dump(depth_model, 'flood_depth_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
print("  ✓ Saved: flood_probability_model.pkl")
print("  ✓ Saved: flood_depth_model.pkl")
print("  ✓ Saved: feature_scaler.pkl")

# Save feature list for deployment
with open('feature_columns.txt', 'w') as f:
    f.write('\n'.join(feature_cols))
print("  ✓ Saved: feature_columns.txt")

# Summary statistics
print("\n" + "=" * 60)
print("TRAINING COMPLETE - SUMMARY")
print("=" * 60)
print(f"\nModel Performance:")
print(f"  Probability R²: {r2_prob:.4f}")
print(f"  Depth R²:       {r2_depth:.4f}")
print(f"\nPrediction Statistics:")
print(f"  Flood Probability: {grid_gdf['pred_flood_prob'].min():.4f} to {grid_gdf['pred_flood_prob'].max():.4f}")
print(f"  Flood Depth:       {grid_gdf['pred_depth_m'].min():.2f}m to {grid_gdf['pred_depth_m'].max():.2f}m")
print(f"  High-risk cells:   {(grid_gdf['pred_flood_prob'] > 0.3).sum()} ({(grid_gdf['pred_flood_prob'] > 0.3).sum() / len(grid_gdf) * 100:.1f}%)")
print(f"\nOutputs ready for BantayBayan Flutter integration!")
print("=" * 60)
