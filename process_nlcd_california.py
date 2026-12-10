"""
Batch-process Annual NLCD Land Cover (CONUS) rasters to California.

For each year this script:
  1. Finds the CONUS Annual NLCD land cover GeoTIFF for that year
  2. Clips it to the California boundary (Extract by Mask)
  3. Projects it to NAD83 / California Albers (EPSG:3310) at 30 m,
     using NEAREST resampling so class codes are never averaged
  4. Rebuilds a clean raster attribute table (Value, Count)
  5. Adds Class_Name, Area_km2 and Area_acres fields to the attribute table
  6. Attaches the official NLCD colormap
  7. Calculates statistics and builds pyramids
  8. Writes a CSV of class areas (km2 and acres) for every year

How to run (from the VS Code terminal):
  & "$env:LOCALAPPDATA\\ESRI\\conda\\envs\\arcgispro-py3-clone\\python.exe" "C:\\GIS LAB MANUAL\\GIS PROGRAMMING\\LU_Data\\process_nlcd_california.py"

Requirements:
  - ArcGIS Pro with a Spatial Analyst license
  - Run with ArcGIS Pro's Python environment (arcgispro-py3).
    In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" ->
    C:\\Program Files\\ArcGIS\\Pro\\bin\\Python\\envs\\arcgispro-py3\\python.exe
  - Close the output rasters in ArcGIS Pro before re-running (file locks).
"""

import csv
import glob
import os
import sys

import arcpy
from arcpy.sa import ExtractByMask

# =============================================================================
# USER SETTINGS - edit these paths
# =============================================================================
# Folder containing the downloaded NLCD folders (searched recursively)
NLCD_ROOT = r"C:\GIS LAB MANUAL\GIS PROGRAMMING\LU_Data"

# California boundary polygon (state outline, not a bounding box)
CA_BOUNDARY = r"C:\GIS LAB MANUAL\GIS PROGRAMMING\LU_Data\California\California.shp"

# Where the California rasters and summary CSV will be written
OUT_FOLDER = r"C:\GIS LAB MANUAL\GIS PROGRAMMING\LU_Data\NLCD_California"

YEARS = range(2013, 2023)  # 2013 through 2023 inclusive

# NAD83 / California Albers (EPSG:3310): the standard statewide
# equal-area projection, recommended for area calculations across California.
TARGET_SR = arcpy.SpatialReference(3310)
CELL_SIZE = 30  # meters, native NLCD resolution

M2_PER_KM2 = 1_000_000
M2_PER_ACRE = 4046.8564224  # international acre

OVERWRITE = True
# =============================================================================

NLCD_CLASSES = {
    11: ("Open Water", (70, 107, 159)),
    12: ("Perennial Ice/Snow", (209, 222, 248)),
    21: ("Developed, Open Space", (222, 197, 197)),
    22: ("Developed, Low Intensity", (217, 146, 130)),
    23: ("Developed, Medium Intensity", (235, 0, 0)),
    24: ("Developed, High Intensity", (171, 0, 0)),
    31: ("Barren Land", (179, 172, 159)),
    41: ("Deciduous Forest", (104, 171, 95)),
    42: ("Evergreen Forest", (28, 95, 44)),
    43: ("Mixed Forest", (181, 197, 143)),
    52: ("Shrub/Scrub", (204, 184, 121)),
    71: ("Grassland/Herbaceous", (223, 223, 194)),
    81: ("Pasture/Hay", (220, 217, 57)),
    82: ("Cultivated Crops", (171, 108, 40)),
    90: ("Woody Wetlands", (184, 217, 235)),
    95: ("Emergent Herbaceous Wetlands", (108, 159, 184)),
}


def log(msg):
    print(msg, flush=True)


def find_nlcd_raster(year):
    """Find the CONUS land cover .tif for a given year under NLCD_ROOT."""
    pattern = os.path.join(NLCD_ROOT, "**", f"Annual_NLCD_LndCov_{year}_CU_*.tif")
    out_norm = os.path.normcase(os.path.abspath(OUT_FOLDER))
    hits = [
        p for p in glob.glob(pattern, recursive=True)
        if ".backups" not in p
        and not os.path.normcase(os.path.abspath(p)).startswith(out_norm)
    ]
    if not hits:
        return None
    if len(hits) > 1:
        log(f"  Note: multiple files found for {year}, using {hits[0]}")
    return hits[0]


def write_clr(path):
    """Write the NLCD colormap file keyed to the real NLCD codes."""
    with open(path, "w") as f:
        for code, (_, (r, g, b)) in sorted(NLCD_CLASSES.items()):
            f.write(f"{code} {r} {g} {b}\n")
    return path


def pick_transformation(from_sr, to_sr, extent=None):
    """Return the first suggested geographic transformation, or '' if none is needed."""
    if from_sr.GCS.name == to_sr.GCS.name:
        return ""
    try:
        options = arcpy.ListTransformations(from_sr, to_sr, extent)
    except Exception:
        options = []
    return options[0] if options else ""


_mask_cache = {}


def get_mask_in(sr):
    """Project the California boundary into the raster's coordinate system (cached)."""
    key = sr.factoryCode or sr.name
    if key in _mask_cache:
        return _mask_cache[key]
    boundary_sr = arcpy.Describe(CA_BOUNDARY).spatialReference
    if boundary_sr.name == sr.name:
        _mask_cache[key] = CA_BOUNDARY
        return CA_BOUNDARY
    out_fc = os.path.join(arcpy.env.scratchGDB, f"CA_mask_{len(_mask_cache)}")
    tr = pick_transformation(boundary_sr, sr)
    log(f"  Projecting California boundary to raster CRS ({sr.name})"
        + (f" using {tr}" if tr else ""))
    arcpy.management.Project(CA_BOUNDARY, out_fc, sr, tr)
    _mask_cache[key] = out_fc
    return out_fc


def process_year(year, clr_path, summary_rows):
    src = find_nlcd_raster(year)
    if src is None:
        log(f"[{year}] No raster found - skipping.")
        return False

    out_tif = os.path.join(OUT_FOLDER, f"NLCD_LndCov_{year}_CA_3310.tif")
    if arcpy.Exists(out_tif) and not OVERWRITE:
        log(f"[{year}] Output exists - skipping (set OVERWRITE = True to redo).")
        return True

    log(f"[{year}] Source: {src}")
    desc = arcpy.Describe(src)
    src_sr = desc.spatialReference
    mask = get_mask_in(src_sr)

    # 1-2. Clip in the native CRS, snapped to the source grid
    clip_tmp = os.path.join(arcpy.env.scratchGDB, f"nlcd_clip_{year}")
    log("  Clipping to California...")
    with arcpy.EnvManager(snapRaster=src, cellSize=src):
        ExtractByMask(src, mask).save(clip_tmp)

    # 3. Project to California Albers with NEAREST (categorical data)
    tr = pick_transformation(src_sr, TARGET_SR, desc.extent)
    log("  Projecting to NAD83 / California Albers (EPSG:3310)"
        + (f" using {tr}" if tr else "") + "...")
    if arcpy.Exists(out_tif):
        arcpy.management.Delete(out_tif)
    arcpy.management.ProjectRaster(
        clip_tmp, out_tif, TARGET_SR, "NEAREST", str(CELL_SIZE), tr
    )

    # 4. Clean attribute table (drops any broken fields carried from the source)
    log("  Rebuilding attribute table...")
    arcpy.management.BuildRasterAttributeTable(out_tif, "Overwrite")

    # 5. Class names and areas (km2 and acres) in the attribute table
    arcpy.management.AddField(out_tif, "Class_Name", "TEXT", field_length=50)
    arcpy.management.AddField(out_tif, "Area_km2", "DOUBLE")
    arcpy.management.AddField(out_tif, "Area_acres", "DOUBLE")
    pixel_m2 = CELL_SIZE * CELL_SIZE
    unknown = []
    fields = ["Value", "Count", "Class_Name", "Area_km2", "Area_acres"]
    with arcpy.da.UpdateCursor(out_tif, fields) as cur:
        for value, count, _, _, _ in cur:
            name = NLCD_CLASSES.get(int(value), ("Unknown", None))[0]
            if name == "Unknown":
                unknown.append(int(value))
            area_m2 = count * pixel_m2
            area_km2 = round(area_m2 / M2_PER_KM2, 3)
            area_acres = round(area_m2 / M2_PER_ACRE, 2)
            cur.updateRow([value, count, name, area_km2, area_acres])
            summary_rows.append([year, int(value), name, int(count),
                                 area_km2, area_acres])
    if unknown:
        log(f"  WARNING: unexpected pixel values {unknown} (not NLCD classes)")

    # 6. Colormap
    log("  Adding NLCD colormap...")
    arcpy.management.AddColormap(out_tif, "", clr_path)

    # 7. Statistics and pyramids for fast display
    log("  Calculating statistics and pyramids...")
    arcpy.management.CalculateStatistics(out_tif)
    arcpy.management.BuildPyramids(out_tif, resample_technique="NEAREST")

    arcpy.management.Delete(clip_tmp)
    log(f"  Done -> {out_tif}")
    return True


def main():
    if arcpy.CheckExtension("Spatial") != "Available":
        sys.exit("Spatial Analyst license is not available.")
    arcpy.CheckOutExtension("Spatial")
    arcpy.env.overwriteOutput = True

    if not arcpy.Exists(CA_BOUNDARY):
        sys.exit(f"California boundary not found: {CA_BOUNDARY}")
    os.makedirs(OUT_FOLDER, exist_ok=True)

    clr_path = write_clr(os.path.join(OUT_FOLDER, "nlcd_codes_11-95.clr"))
    summary_rows = []
    done, failed = [], []

    for year in YEARS:
        try:
            if process_year(year, clr_path, summary_rows):
                done.append(year)
            else:
                failed.append(year)
        except Exception as e:
            log(f"[{year}] FAILED: {e}")
            log(arcpy.GetMessages(2))
            failed.append(year)

    if summary_rows:
        csv_path = os.path.join(OUT_FOLDER, "CA_NLCD_class_areas.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Year", "Code", "Class_Name", "Pixels", "Area_km2", "Area_acres"])
            w.writerows(summary_rows)
        log(f"\nClass area summary written to {csv_path}")

    log(f"\nCompleted: {done}")
    if failed:
        log(f"Skipped/failed: {failed}")

    arcpy.CheckInExtension("Spatial")


if __name__ == "__main__":
    main()
