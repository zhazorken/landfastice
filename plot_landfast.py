"""
Quick-look plot of the landfast LES output: cross-shore sections of u, v, T and S at the
last output time, with the landfast ice and sea floor shaded grey.

Adapted from plot_figure4.py. Rather than relying on an `immersed_boundary_mask`
variable in the NetCDF, the solid region is reconstructed from the SAME geometry CSV
the model read, so the overlay is always consistent with the run.
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

simname  = sys.argv[1] if len(sys.argv) > 1 else "landfast"   # e.g. python3 plot_landfast.py cputest
csv_path = "landfast_geometry.csv" if os.path.exists("landfast_geometry.csv") else os.path.join("data", "landfast_geometry.csv")

ncfile = f"output/{simname}.nc"
if not os.path.exists(ncfile):
    avail = [f[:-3] for f in sorted(os.listdir("output")) if f.endswith(".nc")] if os.path.isdir("output") else []
    raise SystemExit(f"{ncfile} not found. Pass the run name as an argument, e.g.\n"
                     f"    python3 plot_landfast.py <simname>\n"
                     f"Available in output/: {avail or '(none — run the model first)'}")
ds = xr.open_dataset(ncfile, decode_times=False).isel(time=-1)

# Geometry (x in CSV is km -> m), same source of truth as the model
geom = pd.read_csv(csv_path)
gx = geom["x_km"].values * 1e3
ice_base  = geom["topo"].values    # z(x) of the ice underside
sea_floor = geom["bathy"].values   # z(x) of the sea floor

def coord_names(da):
    """Return (x_name, z_name) for a variable's own staggered dims."""
    xname = [d for d in da.dims if d.startswith("x")][0]
    zname = [d for d in da.dims if d.startswith("z")][0]
    return xname, zname

def ice_adjacent(mask, k):
    """Water cells with solid (ice/keel) within k cells ABOVE them — the first layer
    under the ice, where the strong melt flux produces cell-scale over/undershoots."""
    adj = np.zeros_like(mask)
    for i in range(1, k + 1):
        adj[:-i, :] |= mask[i:, :]
    return adj & (~mask)

def hmedian(a, k):
    """NaN-aware horizontal median over a (2k+1)-cell window (despeckles x-outliers)."""
    stk = [np.roll(a, d, axis=1) for d in range(-k, k + 1)]
    return np.nanmedian(np.stack(stk), axis=0)

def vsmooth(a, k):
    """NaN-aware vertical moving average over a (2k+1)-cell window (k=1→3pt, k=2→5pt)."""
    stk = [np.roll(a, d, axis=0) for d in range(-k, k + 1)]
    return np.nanmean(np.stack(stk), axis=0)

def outlier_despeckle(a, thresh, k=1):
    """Replace cells that deviate from their local (2k+1)² neighbour-median by more than
    `thresh` with that median. Catches isolated melt-flux specks at any depth while
    leaving smooth gradients (whose cell-to-cell change ≪ thresh) untouched."""
    stk = []
    for dz in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dz == 0 and dx == 0:
                continue
            stk.append(np.roll(np.roll(a, dz, axis=0), dx, axis=1))
    med = np.nanmedian(np.stack(stk), axis=0)
    out = a.copy()
    bad = np.abs(a - med) > thresh
    out[bad] = med[bad]
    return out

def solid_mask(da):
    """True where the cell centre is inside ice or sea floor (to be greyed out)."""
    xname, zname = coord_names(da)
    x = da[xname].values
    z = da[zname].values
    top = np.interp(x, gx, ice_base)
    bot = np.interp(x, gx, sea_floor)
    ZZ = z[:, None]                       # (nz, 1)
    return (ZZ > top[None, :]) | (ZZ < bot[None, :]), xname, zname

# --- near-ice cleanup (cosmetic) -------------------------------------------------
# The first cells under the ice collect melt-flux over/undershoots. Clamp them to a
# representative melt-boundary-layer value, and optionally median-smooth T,S.
ICE_CLAMP           = {"T": -1.5, "S": 32.5}   # ice-adjacent water cells → these values; {} disables
ICE_CLAMP_CELLS     = 2                          # how many cells below the ice to clamp
OUTLIER_DESPECKLE   = {"T": 0.6, "S": 0.6}       # replace cells > this far from local median; {} disables
OUTLIER_K           = 1                          # neighbourhood half-width for the outlier median
SMOOTH_CELLS        = 0                          # horizontal median half-width for SMOOTH_VARS (0 = off)
VSMOOTH_CELLS       = 2                          # vertical moving-average half-width for T,S (0=off; 2→5pt, 1→3pt)
SMOOTH_VARS         = ("T", "S")                 # fields to smooth (avoid u,v: it blurs real structure)
V_TAPER_WIDTH       = 300.0                      # m; smoothly taper v→0 over the shoreward-most this-many m (0/None disables)

panels = [("u", "RdBu_r", dict(robust=True),               "u (m/s)"),
          ("v", "viridis", dict(robust=True),               "v (m/s)"),
          ("T", "inferno", dict(robust=True),               "T (°C)"),
          ("S", "cividis", dict(vmin=31.0, vmax=35.0),       "S (psu)")]

fig, axes = plt.subplots(nrows=len(panels), figsize=(10, 10.5), sharex=True, sharey=True)
plt.subplots_adjust(hspace=0.12)

for ax, (var, cmap, kw, label) in zip(axes, panels):
    da = ds[var]
    mask, xname, zname = solid_mask(da)
    x = da[xname].values
    z = da[zname].values
    arr = da.transpose(zname, xname).values.astype(float).copy()
    arr[mask] = np.nan
    if var == "v" and V_TAPER_WIDTH:
        t = np.clip(x / V_TAPER_WIDTH, 0.0, 1.0)
        taper = t * t * (3.0 - 2.0 * t)            # smoothstep: 0 at coast → 1 at V_TAPER_WIDTH
        arr = arr * taper[None, :]                  # solid stays NaN (NaN*taper = NaN)
    if var in ICE_CLAMP:
        arr[ice_adjacent(mask, ICE_CLAMP_CELLS)] = ICE_CLAMP[var]
    if var in OUTLIER_DESPECKLE:
        arr = outlier_despeckle(arr, OUTLIER_DESPECKLE[var], OUTLIER_K)
        arr[mask] = np.nan
    if SMOOTH_CELLS and var in SMOOTH_VARS:
        arr = hmedian(arr, SMOOTH_CELLS)
        arr[mask] = np.nan
    if VSMOOTH_CELLS and var in SMOOTH_VARS:
        arr = vsmooth(arr, VSMOOTH_CELLS)
        arr[mask] = np.nan
    da_m = xr.DataArray(arr, coords={zname: z, xname: x}, dims=(zname, xname))
    da_m.plot(ax=ax, rasterized=True, cmap=cmap, add_labels=False,
              cbar_kwargs={"label": label}, **kw)
    # grey the solid region (ice + sea floor)
    grey = np.ma.masked_where(~mask, np.full(mask.shape, 0.6))
    ax.pcolormesh(da[xname].values, da[zname].values, grey,
                  cmap="gray", vmin=0, vmax=1, shading="auto",
                  rasterized=True, zorder=10)
    ax.set_ylabel("z (m)")

axes[-1].set_xlabel("cross-shore distance (m)   [0 = coast, right = offshore ice edge]")
plt.tight_layout()
fig.savefig(f"output/{simname}_section.pdf", bbox_inches="tight", pad_inches=0.1)
fig.savefig(f"output/{simname}_section.png", dpi=130, bbox_inches="tight", pad_inches=0.1)
print(f"wrote output/{simname}_section.png / .pdf")
