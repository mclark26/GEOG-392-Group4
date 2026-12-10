"""
Topography map of California from SRTM 30m DEM GeoTIFF.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LightSource
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

try:
    import rasterio
    from rasterio.enums import Resampling
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "rasterio"])
    import rasterio
    from rasterio.enums import Resampling

INPUT_FILE  = "./California_SRTM_30m_DEM.tif"
OUTPUT_FILE = "./California_Topography_Map.png"
TARGET_WIDTH = 2000

print(f"Loading {INPUT_FILE} ...")
with rasterio.open(INPUT_FILE) as src:
    native_h, native_w = src.shape
    out_w  = TARGET_WIDTH
    out_h  = int(native_h * TARGET_WIDTH / native_w)
    bounds = src.bounds
    nodata = src.nodata

    print(f"Native : {native_w} x {native_h}  ->  Render : {out_w} x {out_h}")
    dem = src.read(1, out_shape=(out_h, out_w),
                   resampling=Resampling.bilinear).astype(float)

height, width = dem.shape

if nodata is not None:
    dem = np.where(dem == nodata, np.nan, dem)
dem = np.where(dem < -200,  np.nan, dem)
dem = np.where(dem >  5000, np.nan, dem)

valid    = dem[~np.isnan(dem)]
elev_min = float(valid.min())
elev_max = float(valid.max())
print(f"Elevation : {elev_min:.0f} m  to  {elev_max:.0f} m")

xs = np.linspace(bounds.left,  bounds.right,  width)
ys = np.linspace(bounds.top,   bounds.bottom, height)
XX, YY = np.meshgrid(xs, ys)

dem_fill  = np.where(np.isnan(dem), elev_min, dem)
dx = abs(xs[1] - xs[0]) * 111_320
dy = abs(ys[0] - ys[1]) * 110_540
hillshade = LightSource(azdeg=315, altdeg=35).hillshade(
    dem_fill, vert_exag=8, dx=dx, dy=dy)

terrain_colors = [
    (0.00, "#1a6e8e"),
    (0.03, "#4a9e6b"),
    (0.12, "#7ab648"),
    (0.25, "#b8d45a"),
    (0.38, "#d4c46a"),
    (0.52, "#c8a05a"),
    (0.65, "#b07840"),
    (0.78, "#8c5830"),
    (0.90, "#c8b8a8"),
    (1.00, "#ffffff"),
]
cmap = mcolors.LinearSegmentedColormap.from_list(
    "ca_topo", [(v, c) for v, c in terrain_colors])
norm = mcolors.Normalize(vmin=elev_min, vmax=elev_max)



BG = "#0d1117"
fig_w = 20
map_aspect = height / width          # ~0.915
map_col_w  = fig_w * 0.74            # map takes 74 % of width
map_h      = map_col_w * map_aspect
fig_h      = map_h + 1.6             # +1.6 for title + footnote rows

fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
fig.patch.set_facecolor(BG)

gs_outer = gridspec.GridSpec(
    3, 2,
    figure=fig,
    left=0.03, right=0.98,
    top=0.97,  bottom=0.02,
    width_ratios=[0.74, 0.26],
    height_ratios=[0.09, 0.87, 0.04],
    hspace=0.0, wspace=0.04,
)

title_ax = fig.add_subplot(gs_outer[0, :])
title_ax.set_axis_off()
title_ax.set_facecolor(BG)

title_ax.text(0.5, 0.75, "State of California — Topographic Map",
              transform=title_ax.transAxes,
              ha="center", va="center",
              color="white", fontsize=22, fontweight="bold")
title_ax.text(0.5, 0.18, "NASA SRTM 30m Digital Elevation Model  |  WGS84 (EPSG:4326)",
              transform=title_ax.transAxes,
              ha="center", va="center",
              color="#8899aa", fontsize=12)

ax = fig.add_subplot(gs_outer[1, 0])
ax.set_facecolor(BG)

extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
ax.imshow(hillshade, cmap="gray", extent=extent, origin="upper",
          alpha=0.6, interpolation="bilinear")

dem_rgba         = cmap(norm(dem))
dem_rgba[..., 3] = np.where(np.isnan(dem), 0.0, 0.75)
ax.imshow(dem_rgba, extent=extent, origin="upper", interpolation="bilinear")

major_step, minor_step = 500, 100
major_levels = np.arange(
    np.floor(elev_min / major_step) * major_step,
    np.ceil (elev_max / major_step) * major_step + major_step, major_step)
minor_levels = np.arange(
    np.floor(elev_min / minor_step) * minor_step,
    np.ceil (elev_max / minor_step) * minor_step + minor_step, minor_step)

ax.contour(XX, YY, dem, levels=minor_levels,
           colors="white", linewidths=0.2, alpha=0.18)
cs = ax.contour(XX, YY, dem, levels=major_levels,
                colors="white", linewidths=0.6, alpha=0.5)
ax.clabel(cs, inline=True, fontsize=5.5, fmt="%d m",
          colors="white", inline_spacing=3)

ax.set_xlim(bounds.left, bounds.right)
ax.set_ylim(bounds.bottom, bounds.top)
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_edgecolor("#334455")

ax.annotate("N", xy=(0.967, 0.955), xycoords="axes fraction",
            fontsize=15, color="white", fontweight="bold",
            ha="center", va="bottom")
ax.annotate("", xy=(0.967, 0.955), xycoords="axes fraction",
            xytext=(0.967, 0.90), textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color="white", lw=2.0))

gs_right = gridspec.GridSpecFromSubplotSpec(
    2, 1,
    subplot_spec=gs_outer[1, 1],
    height_ratios=[0.42, 0.58],
    hspace=0.06,
)

cbar_host = fig.add_subplot(gs_right[0])
cbar_host.set_facecolor(BG)
cbar_host.set_axis_off()

from mpl_toolkits.axes_grid1.inset_locator import inset_axes
cbar_ax = inset_axes(cbar_host, width="28%", height="90%",
                     loc="center", borderpad=0)
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label("Elevation (m)", color="white", fontsize=14, labelpad=12)
cbar.ax.yaxis.set_tick_params(color="white", labelsize=12)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
cbar.outline.set_edgecolor("#334455")

cbar_host.set_title("Elevation Scale", color="white",
                    fontsize=14, fontweight="bold", pad=6)

leg_host = fig.add_subplot(gs_right[1])
leg_host.set_facecolor(BG)
leg_host.set_axis_off()
leg_host.set_title("Legend", color="white",
                   fontsize=15, fontweight="bold", pad=8)

legend_elements = [
    mpatches.Patch(facecolor="#1a6e8e", edgecolor="#556677",
                   label="Below sea level"),
    mpatches.Patch(facecolor="#4a9e6b", edgecolor="#556677",
                   label="Coastal lowlands (0–200 m)"),
    mpatches.Patch(facecolor="#b8d45a", edgecolor="#556677",
                   label="Valley / Plains (200–500 m)"),
    mpatches.Patch(facecolor="#c8a05a", edgecolor="#556677",
                   label="Foothills (500–1,500 m)"),
    mpatches.Patch(facecolor="#8c5830", edgecolor="#556677",
                   label="High Sierra (1,500–3,500 m)"),
    mpatches.Patch(facecolor="#e0d8d0", edgecolor="#556677",
                   label="Peaks / Snow (3,500+ m)"),
    Line2D([0], [0], color="white", lw=2.5, alpha=0.65,
           label="Major contour (500 m)"),
    Line2D([0], [0], color="white", lw=1.0, alpha=0.30,
           label="Minor contour (100 m)"),
]

leg = leg_host.legend(
    handles=legend_elements,
    loc="upper left",
    bbox_to_anchor=(0.02, 0.97),
    framealpha=0.0,
    facecolor=BG,
    edgecolor="none",
    labelcolor="white",
    fontsize=13,
    borderpad=0.5,
    labelspacing=0.85,
    handlelength=2.2,
    handleheight=1.6,
    handletextpad=1.0,
    ncol=1,
)
leg.set_frame_on(False)

line_y = gs_right[1].get_position(fig).y1   # top of legend cell
fig.add_artist(plt.Line2D(
    [gs_outer[1, 1].get_position(fig).x0,
     gs_outer[1, 1].get_position(fig).x1],
    [line_y, line_y],
    transform=fig.transFigure,
    color="#334455", linewidth=0.8, clip_on=False,
))

right_pos = gs_outer[1, 1].get_position(fig)
rect = mpatches.FancyBboxPatch(
    (right_pos.x0, right_pos.y0),
    right_pos.width, right_pos.height,
    boxstyle="square,pad=0",
    linewidth=1, edgecolor="#334455", facecolor="none",
    transform=fig.transFigure, clip_on=False,
)
fig.add_artist(rect)

foot_ax = fig.add_subplot(gs_outer[2, :])
foot_ax.set_axis_off()
foot_ax.set_facecolor(BG)
foot_ax.text(0.99, 0.5,
             f"Source: NASA SRTM 30m  |  Rendered at {out_w}x{out_h}"
             f"  |  Elevation range: {elev_min:.0f} m to {elev_max:.0f} m",
             transform=foot_ax.transAxes,
             ha="right", va="center", color="#445566", fontsize=8)

print("Rendering and saving PNG...")
plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor(), format="png")
plt.close()
print(f"Done! Saved to {OUTPUT_FILE}")
