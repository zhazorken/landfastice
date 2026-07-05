"""
Generate an idealized 2-D under-landfast-ice geometry for the coastal LES,
written in the SAME format as pineislandbath.csv (columns: x_km, bathy, topo)
so that read_bathymetry.jl can ingest it unchanged.

Orientation:
  x = 0     -> shoreward (coast / closed western wall), shallow
  x = Lx    -> offshore landfast-ice edge (eastern OPEN boundary), deep
Geometry:
  bathy : sea-floor elevation [m], gently deepening offshore
  topo  : ice-base elevation  [m], flat level-ice draft carved by ridge keels
"""
import numpy as np, csv

Lx_km   = 3.0           # 3 km cross-shore domain (proposal: 3 km)
dx_km   = 0.005         # 5 m geometry sampling (finer than the 3 m grid)
floor_shore = -28.0     # sea floor at the coast  [m]
floor_edge  = -48.0     # sea floor at the ice edge [m]  (~50 m domain)
level_draft = -2.0      # level landfast-ice draft [m]

# Idealized ridge keels: (center_km, keel-tip elevation [m], half-width_km)
keels = [(0.40, -14.0, 0.050),
         (0.90, -20.0, 0.070),
         (1.40, -12.0, 0.040),
         (1.90, -22.0, 0.080),
         (2.40, -16.0, 0.050),
         (2.70, -13.0, 0.050)]

x = np.round(np.arange(0.0, Lx_km + dx_km/2, dx_km), 6)
bathy = floor_shore + (floor_edge - floor_shore) * (x / Lx_km)
topo  = np.full_like(x, level_draft)
for xc, ztip, hw in keels:
    d = np.abs(x - xc)
    inside = d < hw
    z_keel = level_draft + (ztip - level_draft) * (1.0 - d/hw)
    topo[inside] = np.minimum(topo[inside], z_keel[inside])

with open("landfast_keels.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x_km", "bathy", "topo"])
    for xi, bi, ti in zip(x, bathy, topo):
        w.writerow([xi, round(float(bi), 4), round(float(ti), 4)])

print("wrote landfast_keels.csv  npoints =", len(x))
print("floor range [m]:", bathy.min(), bathy.max())
print("ice-base range [m]:", topo.min(), topo.max())
print("water column at shore [m]:", topo[0]-bathy[0], " at edge [m]:", topo[-1]-bathy[-1])
