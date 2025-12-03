import rasterio
from rasterio.merge import merge
import glob
from pathlib import Path

# Merge elevation tiles
elevation_files = glob.glob('philippines_elevation-*.tif')
elevation_mosaics = []

for file in elevation_files:
    src = rasterio.open(file)
    elevation_mosaics.append(src)

# Merge into single raster
mosaic_elev, out_trans_elev = merge(elevation_mosaics)

# Save merged elevation
out_meta = elevation_mosaics[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic_elev.shape[1],
    "width": mosaic_elev.shape[2],
    "transform": out_trans_elev,
    "compress": "lzw"
})

with rasterio.open('philippines_elevation_merged.tif', 'w', **out_meta) as dest:
    dest.write(mosaic_elev)

print("✓ Elevation merged")

# Close sources
for src in elevation_mosaics:
    src.close()

# Merge slope tiles
slope_files = glob.glob('philippines_slope-*.tif')
slope_mosaics = []

for file in slope_files:
    src = rasterio.open(file)
    slope_mosaics.append(src)

mosaic_slope, out_trans_slope = merge(slope_mosaics)

with rasterio.open('philippines_slope_merged.tif', 'w', **out_meta) as dest:
    dest.write(mosaic_slope)

print("✓ Slope merged")

for src in slope_mosaics:
    src.close()

# Merge flow accumulation (if you have it split too)
flow_files = glob.glob('philippines_flow_accumulation-*.tif')
if flow_files:
    flow_mosaics = [rasterio.open(f) for f in flow_files]
    mosaic_flow, out_trans_flow = merge(flow_mosaics)
    
    with rasterio.open('philippines_flow_accumulation_merged.tif', 'w', **out_meta) as dest:
        dest.write(mosaic_flow)
    
    for src in flow_mosaics:
        src.close()
    print("✓ Flow accumulation merged")
