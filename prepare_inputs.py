"""
prepare_inputs.py — turn the field .mat files into model-ready inputs.

Reads:
  sample_ice_geometry_trimmed.mat : along-track transect (distance-to-coast, bathymetry,
                                    keel draft, surface freeboard) near Utqiagvik
  sample_ctd_profile.mat          : the 18-19 Apr 2025 CTD cast (CT, SA vs depth)

Writes (into data/):
  landfast_geometry.csv   columns x_km, bathy, topo   -> read by read_bathymetry.jl
  ctd_profile.csv         columns z_m, CT, SA          -> the literal processed cast
  ../scripts/ctd_fit_params.jl   const Julia params of a GPU-safe analytic fit to the cast

Also writes two PNG sanity-check figures.
"""
import numpy as np, scipy.io as sio
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE     # write model inputs next to this script (flat layout)
SCR  = HERE

# ----------------------------------------------------------------------------- geometry
g = sio.loadmat(os.path.join(HERE, "sample_ice_geometry_trimmed.mat"),
                squeeze_me=True, struct_as_record=False)
d    = np.asarray(g["distances_to_coast"], float)   # m from coast
bath = np.asarray(g["bathymetry"], float)           # sea-floor elevation z [m], + = above MSL
keel = np.asarray(g["keeldepth"], float)            # ice-base elevation z [m], negative = draft

good = np.isfinite(d) & np.isfinite(bath) & np.isfinite(keel)
d, bath, keel = d[good], bath[good], keel[good]

# The track is not strictly monotonic in distance, so bin onto a regular 2 m grid
# (finer than the 3 m model grid) and average; fill empty near-coast bins by holding
# the nearest valid value (np.interp extrapolates flat at the ends).
dx = 2.0
edges   = np.arange(0.0, np.ceil(d.max()/dx)*dx + dx, dx)
centers = 0.5*(edges[:-1] + edges[1:])
idx = np.digitize(d, edges) - 1
bath_b = np.full(centers.shape, np.nan)
keel_b = np.full(centers.shape, np.nan)
for b in range(len(centers)):
    sel = idx == b
    if sel.any():
        bath_b[b] = np.nanmean(bath[sel])
        keel_b[b] = np.nanmean(keel[sel])
valid = np.isfinite(bath_b)
bath_b = np.interp(centers, centers[valid], bath_b[valid])
keel_b = np.interp(centers, centers[np.isfinite(keel_b)], keel_b[np.isfinite(keel_b)])

# Restrict to the connected offshore basin. With a periodic-in-y extrusion, any water
# shoreward of a grounded ridge (where the keel reaches the sea floor) is a disconnected
# pocket and not physical to include. Keep only the region offshore of the offshore-most
# sealed column, and re-zero x so the trimmed domain's closed western wall *is* that
# grounded keel barrier. Set MIN_WCT larger (e.g. 1.0) to start in deeper water.
MIN_WCT = 0.3   # m; water column at or below this is treated as sealed
TRIM_TO_CONNECTED = True
if TRIM_TO_CONNECTED:
    blocked = (keel_b - bath_b) <= MIN_WCT
    if blocked.any():
        cut = int(np.where(blocked)[0].max()) + 1
        x0  = centers[cut]
        centers = centers[cut:] - x0
        bath_b  = bath_b[cut:]
        keel_b  = keel_b[cut:]
        print(f"trim: removed disconnected onshore region x < {x0:.0f} m "
              f"(grounded barrier) -> domain {centers[-1]:.0f} m, {len(centers)} cells")
    # Drop a thin leading "sill" at the new western wall (the immediate foot of the
    # grounded ridge) so the closed wall sits in a healthy water column, not a near-pinch.
    MIN_START_WCT = 2.0  # m
    lead = 0
    while lead < len(centers) and (keel_b[lead] - bath_b[lead]) < MIN_START_WCT:
        lead += 1
    if lead > 0:
        x0 = centers[lead]
        centers = centers[lead:] - x0
        bath_b  = bath_b[lead:]
        keel_b  = keel_b[lead:]
        print(f"trim: removed {lead}-cell leading sill (wct < {MIN_START_WCT} m) "
              f"-> wall now in {keel_b[0]-bath_b[0]:.1f} m water; domain {centers[-1]:.0f} m, {len(centers)} cells")

grounded = np.sum(keel_b < bath_b)   # ice base below sea floor -> grounded keel (solid)
print(f"geometry: {len(centers)} cells, x 0->{centers[-1]:.0f} m")
print(f"  sea floor z [m]: {bath_b.min():.2f} .. {bath_b.max():.2f}")
print(f"  ice base  z [m]: {keel_b.min():.2f} .. {keel_b.max():.2f}")
print(f"  grounded-keel cells remaining: {grounded}")

import csv
with open(os.path.join(DATA, "landfast_geometry.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["x_km", "bathy", "topo"])
    for xi, bi, ti in zip(centers, bath_b, keel_b):
        w.writerow([round(xi/1e3, 6), round(float(bi), 4), round(float(ti), 4)])

# ----------------------------------------------------------------------------- CTD cast
c = sio.loadmat(os.path.join(HERE, "sample_ctd_profile.mat"),
                squeeze_me=True, struct_as_record=False)["ctd_profile"]
depth = np.asarray(c.depth, float)
CT    = np.asarray(c.CT, float)     # Conservative Temperature [°C]
SA    = np.asarray(c.SA, float)     # Absolute Salinity [g/kg]
m = np.isfinite(depth) & np.isfinite(CT) & np.isfinite(SA)
depth, CT, SA = depth[m], CT[m], SA[m]
z = -depth
o = np.argsort(z); z, CT, SA = z[o], CT[o], SA[o]

with open(os.path.join(DATA, "ctd_profile.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["z_m", "CT", "SA"])
    for zi, ti, si in zip(z, CT, SA):
        w.writerow([round(float(zi), 3), round(float(ti), 4), round(float(si), 4)])

# Analytic, GPU-safe stratification fit:  f(z) = a + b*z + c*tanh((z - z0)/h)
def model(z, a, b, cc, z0, h):
    return a + b*z + cc*np.tanh((z - z0)/h)

pT, _ = curve_fit(model, z, CT, p0=[-0.55, 0.0, -1.05, -6.0, 1.0], maxfev=20000)
pS, _ = curve_fit(model, z, SA, p0=[33.8, 0.0, -1.20, -6.0, 1.0], maxfev=20000)
rT = np.sqrt(np.mean((model(z, *pT) - CT)**2))
rS = np.sqrt(np.mean((model(z, *pS) - SA)**2))
print(f"CTD fit RMS:  CT = {rT:.3f} °C,  SA = {rS:.3f} g/kg")

with open(os.path.join(SCR, "ctd_fit_params.jl"), "w") as f:
    f.write("# Auto-generated by prepare_inputs.py from sample_ctd_profile.mat — do not edit.\n")
    f.write("# Stratification fit  f(z) = a + b*z + c*tanh((z - z0)/h)  (z negative downward)\n")
    f.write(f"# Fit RMS: CT = {rT:.3f} C, SA = {rS:.3f} g/kg ; cast {str(c.file)}\n")
    for name, p in (("T", pT), ("S", pS)):
        a, b, cc, z0, h = p
        f.write(f"const a{name}, b{name}, c{name}, z0{name}, h{name} = "
                f"{a:.8g}, {b:.8g}, {cc:.8g}, {z0:.8g}, {h:.8g}\n")
    # clamp range: the profile is held constant outside the measured cast so the fit's
    # linear term is not extrapolated below the deepest sample
    f.write(f"const z_cast_min, z_cast_max = {z.min():.4f}, {z.max():.4f}\n")

# ----------------------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(7, 5), sharey=True)
zz = np.linspace(z.min()-7, z.max()+1, 300)   # extend below cast to show flat extrapolation
ax[0].plot(CT, z, "o", ms=3, label="CTD"); ax[0].plot(model(zz, *pT), zz, "-", label="fit")
ax[1].plot(SA, z, "o", ms=3); ax[1].plot(model(zz, *pS), zz, "-")
ax[0].set_xlabel("CT (°C)"); ax[1].set_xlabel("SA (g/kg)"); ax[0].set_ylabel("z (m)")
ax[0].legend(); fig.suptitle("CTD cast vs analytic fit used by the model")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "ctd_fit_check.png"), dpi=120)

fig, ax = plt.subplots(figsize=(11, 3.4))
ax.fill_between(centers, keel_b, keel_b.max()+1, color="#cfe8f3")
ax.fill_between(centers, bath_b.min()-2, bath_b, color="#caa472")
ax.fill_between(centers, bath_b, keel_b, color="#1b6ca8", alpha=0.25)
ax.plot(centers, keel_b, "k", lw=0.8); ax.plot(centers, bath_b, color="#5a3d1e", lw=0.8)
ax.set_xlim(0, centers[-1]); ax.set_xlabel("distance to coast (m)"); ax.set_ylabel("z (m)")
ax.set_title("Real landfast-ice transect (keel draft over bathymetry)")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "geometry_check.png"), dpi=120)
print("wrote landfast_geometry.csv, ctd_profile.csv, ctd_fit_params.jl")
