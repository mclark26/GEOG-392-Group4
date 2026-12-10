"""
NLCD California land cover maps, 2013 vs 2023, plus a change map.
GEOG 392 Group 4 - California Wildfire Risk, 2013-2023 (Land Cover Change)

Outputs:
  CA_landcover_<y1>_<y2>.png              side-by-side land cover maps
  CA_landcover_change_<y1>_<y2>.png       change map (changed pixels colored by new class)
  CA_net_change_chart_<y1>_<y2>.png       net area change by class
  CA_class_area_change_<y1>_<y2>.csv      area per class each year + change
  CA_transition_matrix_km2_<y1>_<y2>.csv  from-class x to-class area (km2)

Usage:
    python nlcd_california_maps.py <path to NLCD zip or unzipped folder> [output_folder]

Needs: rasterio, numpy, matplotlib, pandas
    pip install rasterio numpy matplotlib pandas
"""
import sys, re, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# ---- Official NLCD legend -------------------------------------------------
NLCD = {
    11: ("Open Water", "#466b9f"),
    12: ("Perennial Ice/Snow", "#d1def8"),
    21: ("Developed, Open Space", "#dec5c5"),
    22: ("Developed, Low Intensity", "#d99282"),
    23: ("Developed, Medium Intensity", "#eb0000"),
    24: ("Developed, High Intensity", "#ab0000"),
    31: ("Barren Land", "#b3ac9f"),
    41: ("Deciduous Forest", "#68ab5f"),
    42: ("Evergreen Forest", "#1c5f2c"),
    43: ("Mixed Forest", "#b5c58f"),
    52: ("Shrub/Scrub", "#ccb879"),
    71: ("Grassland/Herbaceous", "#dfdfc2"),
    81: ("Pasture/Hay", "#dcd939"),
    82: ("Cultivated Crops", "#ab6c28"),
    90: ("Woody Wetlands", "#b8d9eb"),
    95: ("Emergent Herbaceous Wetlands", "#6c9fb8"),
}
CODES = sorted(NLCD)
NODATA = 250

# Max pixels on the long side for plotting (keeps memory/time sane).
# Statistics are computed at full resolution in blocks.
PLOT_MAX = 4000


def find_rasters(src: Path, workdir: Path):
    """Return {year: tif_path} for land-cover rasters in a zip or folder."""
    if src.suffix.lower() == ".zip":
        out = workdir / "nlcd_unzipped"
        if not out.exists():
            print(f"Unzipping {src.name} ...")
            with zipfile.ZipFile(src) as z:
                z.extractall(out)
        src = out
    tifs = [p for p in src.rglob("*") if p.suffix.lower() in (".tif", ".tiff", ".img")]
    years = {}
    for p in tifs:
        m = re.search(r"(19|20)\d{2}", p.name)
        if m:
            years.setdefault(int(m.group(0)), p)
    if not years:
        sys.exit(f"No dated .tif/.img rasters found under {src}")
    print("Rasters found:", {y: p.name for y, p in sorted(years.items())})
    return years


def read_downsampled(path: Path):
    with rasterio.open(path) as ds:
        scale = max(ds.width, ds.height) / PLOT_MAX
        scale = max(scale, 1)
        shape = (int(ds.height / scale), int(ds.width / scale))
        arr = ds.read(1, out_shape=shape, resampling=Resampling.mode)
        b = ds.bounds
        extent = (b.left, b.right, b.bottom, b.top)
        res_m = ds.res[0]
    return arr, extent, res_m


def landcover_cmap():
    """Colormap in 'index space' (0..15), since NLCD codes are not consecutive."""
    colors = [NLCD[c][1] for c in CODES]
    return ListedColormap(colors), CODES


def to_index(arr):
    idx = np.full(arr.shape, np.nan)
    for i, c in enumerate(CODES):
        idx[arr == c] = i
    return idx


def plot_landcover(ax, arr, extent, title):
    cmap, _ = landcover_cmap()
    norm = BoundaryNorm(np.arange(-0.5, len(CODES) + 0.5), cmap.N)
    ax.imshow(to_index(arr), cmap=cmap, norm=norm, extent=extent,
              interpolation="nearest")
    ax.set_title(title, fontsize=14, weight="bold")
    ax.set_axis_off()
    add_north_arrow(ax)
    add_scale_bar(ax, extent)


def add_north_arrow(ax, x=0.90, y=0.93, size=0.07):
    """North arrow in axes-fraction coordinates (top-right by default).
    In California Albers (EPSG:3310) grid north is close to true north."""
    ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", edgecolor="black",
                                width=5, headwidth=14, headlength=12))
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=14, fontweight="bold")


def add_scale_bar(ax, extent, km_steps=(0, 50, 100, 200), x_frac=0.06, y_frac=0.05):
    """Alternating black/white scale bar in map units (meters), lower-left by default."""
    from matplotlib.patches import Rectangle
    left, right, bottom, top = extent
    h = (top - bottom) * 0.012
    x0 = left + (right - left) * x_frac
    y0 = bottom + (top - bottom) * y_frac
    for i in range(len(km_steps) - 1):
        a, b = km_steps[i] * 1000, km_steps[i + 1] * 1000
        ax.add_patch(Rectangle((x0 + a, y0), b - a, h, facecolor="black" if i % 2 == 0 else "white",
                               edgecolor="black", linewidth=0.8, zorder=5))
    for k in km_steps:
        ax.text(x0 + k * 1000, y0 - h * 0.8, str(k), ha="center", va="top", fontsize=9, zorder=5)
    ax.text(x0 + km_steps[-1] * 1000 + (right - left) * 0.015, y0 + h / 2, "km",
            ha="left", va="center", fontsize=9, zorder=5)


def change_stats(p1: Path, p2: Path):
    """Full-resolution transition matrix (pixel counts), read in blocks."""
    lut = {c: i for i, c in enumerate(CODES)}
    n = len(CODES)
    mat = np.zeros((n, n), dtype=np.int64)
    with rasterio.open(p1) as a, rasterio.open(p2) as b:
        if (a.width, a.height) != (b.width, b.height):
            sys.exit("The two years have different grid sizes; can't compare pixel-by-pixel.")
        pix_area_km2 = abs(a.res[0] * a.res[1]) / 1e6
        for _, win in a.block_windows(1):
            x = a.read(1, window=win).ravel()
            y = b.read(1, window=win).ravel()
            valid = np.isin(x, CODES) & np.isin(y, CODES)
            x, y = x[valid], y[valid]
            xi = np.searchsorted(CODES, x)
            yi = np.searchsorted(CODES, y)
            np.add.at(mat, (xi, yi), 1)
    names = [NLCD[c][0] for c in CODES]
    df = pd.DataFrame(mat * pix_area_km2, index=names, columns=names)
    return df


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).expanduser()
    out = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else src.parent / "nlcd_maps"
    out.mkdir(parents=True, exist_ok=True)

    years = find_rasters(src, out)
    y1 = 2013 if 2013 in years else min(years)
    y2 = 2023 if 2023 in years else max(years)
    print(f"Comparing {y1} -> {y2}")

    a1, extent, res = read_downsampled(years[y1])
    a2, _, _ = read_downsampled(years[y2])

    legend = [Patch(color=NLCD[c][1], label=f"{c}  {NLCD[c][0]}") for c in CODES
              if (a1 == c).any() or (a2 == c).any()]

    # ---- Figure 1: side-by-side land cover --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    plot_landcover(axes[0], a1, extent, f"California Land Cover {y1}")
    plot_landcover(axes[1], a2, extent, f"California Land Cover {y2}")
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("NLCD Land Cover, California", fontsize=18, weight="bold")
    fig.text(0.99, 0.01, "Data: USGS Annual NLCD", ha="right", fontsize=8, color="gray")
    plt.tight_layout(rect=(0, 0.1, 1, 0.95))
    f1 = out / f"CA_landcover_{y1}_{y2}.png"
    fig.savefig(f1, dpi=200); plt.close(fig)

    # ---- Figure 2: change map ----------------------------------------------
    valid = np.isin(a1, CODES) & np.isin(a2, CODES)
    changed = valid & (a1 != a2)
    fig, ax = plt.subplots(figsize=(10, 12))
    base = np.where(valid, 0.0, np.nan)
    ax.imshow(base, cmap=ListedColormap(["#e8e8e8"]), extent=extent, interpolation="nearest")
    # color changed pixels by their NEW class
    new_idx = np.where(changed, to_index(a2), np.nan)
    cmap, _ = landcover_cmap()
    norm = BoundaryNorm(np.arange(-0.5, len(CODES) + 0.5), cmap.N)
    ax.imshow(new_idx, cmap=cmap, norm=norm, extent=extent, interpolation="nearest")
    ax.set_title(f"Land Cover Change {y1}–{y2}\n(changed pixels colored by {y2} class; gray = no change)",
                 fontsize=13, weight="bold")
    ax.set_axis_off()
    add_north_arrow(ax)
    add_scale_bar(ax, extent, km_steps=(0, 50, 100, 200), x_frac=0.04, y_frac=0.33)
    ch_legend = [Patch(color="#e8e8e8", label="No change")] + \
        [Patch(color=NLCD[c][1], label=NLCD[c][0]) for c in CODES if (a2[changed] == c).any()]
    ax.legend(handles=ch_legend, loc="lower left", fontsize=8, frameon=True)
    f2 = out / f"CA_landcover_change_{y1}_{y2}.png"
    fig.savefig(f2, dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- Stats --------------------------------------------------------------
    print("Computing full-resolution change statistics ...")
    tm = change_stats(years[y1], years[y2])
    tm.round(2).to_csv(out / f"CA_transition_matrix_km2_{y1}_{y2}.csv")
    summary = pd.DataFrame({
        f"{y1}_km2": tm.sum(axis=1),
        f"{y2}_km2": tm.sum(axis=0),
    })
    summary["change_km2"] = summary[f"{y2}_km2"] - summary[f"{y1}_km2"]
    summary["change_pct"] = 100 * summary["change_km2"] / summary[f"{y1}_km2"].replace(0, np.nan)
    summary = summary[(summary[f"{y1}_km2"] > 0) | (summary[f"{y2}_km2"] > 0)]
    summary.round(2).to_csv(out / f"CA_class_area_change_{y1}_{y2}.csv")

    # bar chart of net change
    s = summary.sort_values("change_km2")
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [NLCD[next(c for c in CODES if NLCD[c][0] == n)][1] for n in s.index]
    ax.barh(s.index, s["change_km2"], color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Net area change (km²)")
    ax.set_title(f"Net Land Cover Change in California, {y1}–{y2}", weight="bold")
    plt.tight_layout()
    f3 = out / f"CA_net_change_chart_{y1}_{y2}.png"
    fig.savefig(f3, dpi=200); plt.close(fig)

    total = tm.values.sum()
    changed_area = total - np.trace(tm.values)
    print(f"\nTotal mapped area: {total:,.0f} km²")
    print(f"Changed area: {changed_area:,.0f} km² ({100*changed_area/total:.2f}%)")
    print("\n", summary.round(1).to_string())
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
