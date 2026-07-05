# Landfast-ice coastal LES — adaptation notes

A 2-D (x–z, flat-in-y) immersed-boundary nonhydrostatic Oceananigans model of ocean
circulation beneath coastal **landfast** sea ice (offshore of Utqiagvik), adapted from
the Antarctic ice-shelf-cavity model `icecavity.jl`. The numerical skeleton is
deliberately unchanged; only the physics that differs between the two settings has been
swapped.

## Run it

```bash
# 1. (OPTIONAL) rebuild model inputs from the .mat files. The generated files
#    (landfast_geometry.csv, ctd_profile.csv, ctd_fit_params.jl) are already included,
#    so you can skip this unless you change the .mat data.
python3 prepare_inputs.py         # (or, in MATLAB:  >> prepare_inputs  — needs no Python)

# 2. local CPU smoke test (short)
julia --project landfast.jl --stop_time=0.05 --simname=test

# 3. production (GPU, ~1 week) — edit/submit the PBS script
qsub submit_pbs.sh

# 4. quick-look section plot of the last snapshot (Python or MATLAB)
python3 plot_landfast.py          # -> output/landfast_section.png
#   or, in MATLAB:  >> plot_landfast   (-> output/landfast_section_matlab.png)
```

Files can sit **flat in one folder** (the default here) or in the cluster repo's
`scripts/` + `data/` layout — `landfast.jl` resolves `read_bathymetry.jl`, `utils.jl`,
`melt_parameterization.jl`, `ctd_fit_params.jl` and the geometry CSV in either location.
Just keep all the files together. `read_bathymetry.jl` and `utils.jl` are unchanged from
your cavity project except for that path resolution.

## Dependencies

- **Julia (required to run the model):** ≥ 1.10; packages via `Project.toml`/`Manifest.toml`.
- **Python (optional):** only for `prepare_inputs.py` (numpy, scipy, matplotlib) and
  `plot_landfast.py` (also pandas, xarray, netcdf4). Install with
  `conda install numpy scipy matplotlib pandas xarray netcdf4` or the `pip` equivalent.
  Not needed to run the model — the generated inputs are already included, and MATLAB
  versions (`prepare_inputs.m`, `plot_landfast.m`) need no Python.

## Testing on CPU first

### Environment (do this first — fixes the `StaticData` / `GPUArraysCore` errors)

**This stack requires Julia ≥ 1.10. Julia 1.9 cannot run it** — its packages reference
symbols (`StaticData`, `GPUArraysCore`) that don't exist before 1.10, so precompilation
fails. `Project.toml` now declares `julia = "1.10"`, so a fresh resolve on 1.9 stops with
a clear "julia version not satisfied" message instead of a confusing precompile error.

```bash
# 0. check your version — if this prints 1.9.x, that is the whole problem
julia --version

# 1. get Julia 1.10 (matches the cluster's 1.10.9). With juliaup:
#      juliaup add 1.10 && juliaup default 1.10
#    No juliaup? install it:  curl -fsSL https://install.julialang.org | sh
#    (then restart the shell);  or download 1.10 from julialang.org/downloads.
julia --version            # must now be >= 1.10

# 2. install the environment. PREFER the shipped Manifest.toml — it pins the *tested*
#    versions (Julia 1.12.6, Oceananigans 0.109.2, Oceanostics 0.16.15) that this code and
#    the cluster use. On Julia 1.10–1.12 just instantiate it as-is:
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

#    Only if that Manifest refuses to instantiate on your Julia, resolve a fresh one —
#    but pin the major versions first (Project.toml now has Oceananigans = "0.109",
#    Oceanostics = "0.16") so you don't pull an untested newer release:
# mv Manifest.toml Manifest.cluster.toml
# julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

**Use the tested package versions.** A *fresh* resolve on a recent Julia pulls the newest
Oceananigans, whose CPU immersed-boundary path allocates heavily (billions of allocations)
and, combined with Julia 1.12's young threaded GC, can crash (`signal 4` during GC). The
pinned Oceananigans 0.109.2 avoids that and matches the GPU production environment. Run
`Pkg.instantiate()` from the shell, **not** from inside `landfast.jl` (line 2 is
intentionally commented). CUDA is an *optional* import, so on a laptop you can delete the
`CUDA = …` line from `Project.toml` before instantiating; the model warns and runs on CPU.

**Do not use `-t auto` / multithreading for now** — the immersed-BC allocations + Julia
1.12 threaded GC crash. Run single-threaded on CPU; it's slower but stable. CPU is for
sanity checks only — the immersed continuous BCs allocate on the CPU KernelAbstractions
backend (a CPU artifact; on GPU they compile to non-allocating kernels), so long CPU runs
are inherently slow. Do real spin-up / production-resolution runs on the GPU.

### Running on CPU

`--arch` selects the architecture: `auto` (GPU if a working CUDA GPU is found, else CPU),
`cpu`, or `gpu`. Pass `--arch=cpu` to force CPU even on a GPU box. The other knobs make
the test cheap (production resolution is far too large for a laptop):

| flag | production | CPU test | effect |
|---|---|---|---|
| `--arch` | auto/gpu | cpu | force CPU |
| `--dz` | 0.3 | 1.0 | vertical spacing (m); bigger ⇒ far fewer cells |
| `--aspect` | 10 | 8 | Δx = aspect·Δz |
| `--stop_time` | 7 | 0.01 | run length in **days** (0.01 d ≈ 15 min) |
| `--output_interval` | 30 | 5 | output/frame cadence in **minutes** |
| `--max_dt` | 2.0 | 2.0 | max time step in **seconds** (CFL cap; keep ~1–5 s) |
| `--nu` | 1e-4 | 1e-4 | constant ν=κ [m²/s]; lower ⇒ less dissipation, closer to eddying |
| `--checkpoint_interval` | 0.5 | 0.5 | full-state checkpoint cadence in **days** (for resuming) |
| `--pickup` | off | off | resume from the latest checkpoint instead of t=0 |

```bash
# (1) compile-and-step smoke test — ~8k cells (Δx=8 m, Δz=1 m), runs in seconds–minutes
julia --project landfast.jl --arch=cpu --dz=1 --aspect=8 --stop_time=0.01 --output_interval=5 --simname=cputest

# (2) physics sanity — a bit finer, a few minutes
julia --project landfast.jl --arch=cpu --dz=0.5 --aspect=8 --stop_time=0.1 --output_interval=10 --simname=cpucheck

# look at the result
python3 plot_landfast.py        # set simname='cputest' near the top, or run plot_landfast.m
```

What to check on the CPU run, before committing GPU hours:
1. It compiles and steps without error; the progress messenger shows sane CFL and
   max velocities (v should sit near the 0.20 m/s throughflow; u, w grow from the keels).
2. **Melt-flux sign:** the near-ice layer should trend toward the freezing point
   (cooling) and freshen. If it warms/salinifies instead, flip the sign of the returns
   in `melt_parameterization.jl` (see its header note).
3. The two-layer structure and the geometry mask look right in the section plot.

The cluster flags (`module load cuda`, `--pkgimages=no`, the `JULIA_DEPOT_PATH`, the
`#PBS` directives) are GPU/Derecho-specific and are not needed for a local CPU run —
just `julia --project landfast.jl …`.

**Performance / Δt notes.** Run full production resolution (Δz=0.3, aspect=10 → ~73k
cells) only on the GPU — on a single CPU core each step is several seconds (a CG pressure
solve over the immersed grid), so a full-res CPU run takes well over an hour. Always pass
the coarse flags above for CPU. Two things look surprising but are correct: (1) the
reported advective **CFL is tiny** because on a Flat-y grid the 0.20 m/s along-shore
throughflow `v` does *not* enter the CFL — only `u/Δx` and `w/Δz` do, and those are small
until the secondary circulation spins up; (2) Δt starts around the initial guess (0.2 s)
and the `TimeStepWizard` grows it (10%/5 steps) toward `--max_dt` as long as CFL < 0.5.

**Avoid NaNs — keep `--max_dt` small (1–5 s).** The real timestep limit is the *vertical*
CFL `w·Δt/Δz`, not the along-shore `v`. Because the wizard only re-samples CFL every few
steps, a large `--max_dt` (e.g. 200 s) lets `w·Δt/Δz` shoot past 1 between checks during a
transient and the run NaNs. The default 2 s is safe; raise it cautiously and only if the
reported CFL stays well under 0.5. The offshore sponge now also relaxes `u→0`, acting as an
absorbing layer that damps cross-shore noise radiating toward the open boundary; if you
still see grid-scale offshore noise at coarse resolution, widen `sponge_width`, lower
`--max_dt`, or add an SGS/larger viscosity closure (constant `ν=κ=1e-4` is near-zero
dissipation for a coarse grid).

### Pushing toward an eddying regime on CPU

The flow is slow and laminar at coarse resolution; in rough order of value-for-cost:

1. **Raise `--max_dt`.** With CFL ~0.02 you have huge headroom — `--max_dt=8` (or more)
   roughly halves wall-time, and the wizard pulls Δt back automatically if eddies spin up
   and the CFL climbs. Cheapest win, no downside.
2. **Lower dissipation with `--nu`.** `--nu=1e-5` (or `--nu=0` for pure-WENO ILES, letting
   the advection scheme supply grid-scale dissipation) raises the effective Reynolds number
   so shear layers at the keels/boundary can roll up. Pair with finer resolution — at very
   coarse Δx, too little dissipation just makes grid noise (the sponge/drag help).
3. **Double the resolution** (`--dz=0.5 --aspect=4`, ~33k cells): resolves smaller eddies.
   Cost is ~4× cells; with a raised `--max_dt` a 2-day run is a few hours on CPU. This is
   the most honest path to eddies but still under-resolved vs the GPU production grid.

Example "more eddying" CPU run:
```bash
julia --project landfast.jl --arch=cpu --dz=0.5 --aspect=4 --nu=1e-5 --max_dt=8 \
      --stop_time=2 --output_interval=60 --simname=eddy
```

**Multithreading:** the earlier `-t auto` crash was Julia 1.12's young threaded GC choking
on the *newer* Oceananigans' allocation-heavy immersed BCs. On the pinned Oceananigans
0.109.2 it's worth one try with a modest count — `JULIA_NUM_GC_THREADS=1 julia -t 4 …` —
but if it crashes again it isn't worth chasing; the real throughput is on the GPU. A true
eddying LES of this domain is a GPU job at production resolution; CPU is for confirming the
physics and exploring parameters.

### Checkpointing & resuming long runs

The model writes a full-state **checkpoint every `--checkpoint_interval` days (default 0.5)**
to `checkpoints/<simname>_iteration*.jld2`. If a multi-day run is interrupted (crash, or —
as happened once — renaming the folder mid-run, which invalidates the open output-file
handle), relaunch the **same command with `--pickup`** to continue from the latest
checkpoint instead of t=0:

```bash
# original launch
julia --project landfast.jl --arch=cpu --dz=0.25 --aspect=32 --max_dt=40 \
      --stop_time=5 --output_interval=120 --simname=spinup5
# after an interruption — resume:
julia --project landfast.jl --arch=cpu --dz=0.25 --aspect=32 --max_dt=40 \
      --stop_time=5 --output_interval=120 --simname=spinup5 --pickup
```

On `--pickup` the NetCDF writer *appends* (rather than overwriting) so earlier frames are
kept; checkpoints are retained (`cleanup=false`) so a truncated newest file isn't fatal.
**Don't rename or move the run folder / `output/` while Julia is running** — the NetCDF
writer holds that path open for the whole run and reopens it each output interval.

`prepare_inputs.py` (or the equivalent `prepare_inputs.m`, base MATLAB only) converts the
two `.mat` files into model-ready inputs:

- **Geometry** `sample_ice_geometry_trimmed.mat` → `landfast_geometry.csv`
  (`x_km, bathy, topo`, read by the unchanged `read_bathymetry.jl`). The along-track
  distance is binned onto a regular 2 m grid (the raw track is not strictly monotonic)
  and near-coast gaps are flat-filled. The real transect contains a **grounded pressure
  ridge near x ≈ 800 m** whose draft reaches the sea floor and seals the water column.
  Because the run is 2-D extruded periodically in y, anything shoreward of that grounded
  ridge is a disconnected pocket, so `prepare_inputs.py` **trims the domain to the
  connected offshore basin** (everything offshore of the offshore-most sealed column) and
  re-zeros x — the closed western wall of the model *is* the grounded keel. A thin leading
  "sill" cell at that wall (water column < `MIN_START_WCT` = 2 m, the immediate foot of the
  grounded ridge) is also dropped so the wall sits in a healthy ~4 m column rather than a
  near-pinch. The kept domain is ~2.4 km long, opening to the offshore boundary. (Set
  `MIN_WCT`/`MIN_START_WCT` or disable `TRIM_TO_CONNECTED` in `prepare_inputs.py` to change
  or skip this.) Note the open-looking near-wall stretch (x≈0–190 m) is *real* level ice
  over open water, not a trim artifact — the keels begin near x≈190 m.
- **Stratification** `sample_ctd_profile.mat` (the 18–19 Apr 2025 cast, the proposal's
  Fig. 2) → `ctd_profile.csv` plus a GPU-safe analytic fit
  `f(z) = a + b·z + c·tanh((z − z0)/h)` written to `ctd_fit_params.jl`. A raw
  interpolation object can't run inside Oceananigans' GPU kernels, so the cast is fit
  (RMS ≈ 0.05 °C / 0.09 g/kg) and `z` is clamped to the measured range so the fit isn't
  extrapolated below the deepest sample. The fit is used for both the initial condition
  and the offshore sponge target. `ctd_fit_check.png` overlays fit vs cast.

To use a different cast/transect, drop in new `.mat` files and re-run `prepare_inputs.py`;
nothing in `landfast.jl` needs editing. (`make_landfast_csv.py` is kept as a way to
generate a fully *idealized* geometry instead — pass `--bathymetry=landfast_keels.csv`.)

## What changed vs. `icecavity.jl`

| Aspect | ice-shelf cavity | landfast (this model) |
|---|---|---|
| Horizontal extent | ~67 km (Pine Island) | 3 km (`landfast_keels.csv`) |
| Depth | ~1000 m | ~50 m |
| Resolution | aspect=4, Δz=2 m | aspect=10, Δz=0.3 m (3 m × 0.3 m) |
| `--dz` type | `Int` | `Float64` (so 0.3 is allowed) |
| `--stop_time` / `--output_interval` | seconds / minutes literals | now interpreted in **days** / **minutes** |
| Coriolis | `FPlane(latitude=-75)` | `FPlane(latitude=+71.3)` (Utqiagvik) |
| Roughness `z₀` | 0.1 m | 0.01 m (keeps log-drag well-posed at Δz=0.3 m) |
| Stratification | linear S from N² | from the **real CTD cast** (two-layer; analytic fit in `ctd_fit_params.jl`) |
| Geometry | Pine Island CSV | **real ice-draft/bathymetry transect** (incl. a grounded keel) |
| Forcing/BC | melt-plume inflow | along-shore throughflow `v∞` nudged in an **offshore sponge** (0.20 m/s); east open/radiating; T,S from cast |
| Ice tracer BC | fixed meltwater salinity | **3-equation melt parameterization** (heat + salt fluxes) on the ice underside |
| Drag (immersed) | all faces | quadratic drag on **all faces** (ice underside *and* sea floor) and **all 3 velocity components incl. along-shore v**, using the full speed √(u²+v²+w²) — the "mechanical stress on landfast ice" term |

Geometry orientation: `x=0` is the coast (closed western wall, shallow), `x=Lx` is the
offshore landfast-ice edge (eastern open boundary, deep). Warm/salty water enters from
the east and its shoreward penetration is modulated by the ridge keels — directly the
setup for research question 5.3.1 ("how far beneath the landfast ice edge does ocean
variability extend?").

### Why u, w are small at first — and what drives them

The keels are **extruded in y**, so the along-shore throughflow `v` runs *parallel* to
them and is not blocked. The cross-shore `u` and vertical `w` are therefore **secondary**
circulation, generated by a chain that only works once drag acts on `v`:

1. quadratic drag on `v` at the ice/keel/floor faces builds an along-shore boundary layer;
2. Coriolis turns that sheared `v` into a cross-shore Ekman flow `u` (spin-up ≈ inertial
   period, **~12.6 h**; throughflow transit ≈ **3.4 h**);
3. `u` crossing the keels is deflected vertically → `w`, with structure set by the keels;
4. melt buoyancy (now u★≈0.03 m/s ⇒ convective `w★`≈1–2 cm/s) adds near-ice convection.

Before the drag fix (drag on `u,w` only, speed √(u²+w²)), step 1 was absent and all of
this was ~40× too weak — hence the near-motionless `u,w` you saw. So expect `u,w` to grow
over *hours* of model time, not minutes; a 15-min smoke test will still look quiescent.

**Geometry is already on the native grid.** `GridFittedBoundary(cavity_mask)` evaluates the
mask at every `Nx×Nz` cell centre, so the immersed keels the model "feels" are exactly at
grid resolution; the 2 m CSV is only the data source it samples. At coarse CPU resolution
(Δx≈8 m) keels narrower than a cell are smoothed — that's resolution, not representation;
production Δx=3 m resolves them. Note this smoothing is *not* why `u,w` were weak (the drag
was), so refining the grid alone won't wake up the secondary circulation.

## Melt parameterization (`melt_parameterization.jl`)

Standard three-equation closure (Holland & Jenkins 1999; Jenkins 2011 — the same
framework as your preliminary 1-D line-plume model; ISOMIP+ coefficients). Turbulent
exchange velocities use the **same** drag coefficient as the momentum BC
(γ = Γ·u★, u★ = √(Cᴰ)·|U| with |U| = √(u²+v²+w²)), so momentum/heat/salt exchange are
consistent. Because the along-shore throughflow v dominates |U|, including it is what
makes u★ ≈ 0.03 m/s (not ~1e-3) and melt ≈ 0.2–0.6 m/day rather than near-zero. Applied via
field-dependent flux BCs on the `top` immersed faces (level-ice base + keel tips).

Sanity check across realistic conditions (Cᴰ ≈ 0.022):

| condition | melt rate |
|---|---|
| warm layer (0.4 °C, 34.8 psu), 0.15 m/s | **0.43 m/day** |
| warm layer, 0.02 m/s | 0.06 m/day |
| cold fresh upper layer (−1.8 °C), 0.15 m/s | ≈ 0 (slight refreezing) |

The warm-intrusion melt matches your proposal's preliminary 1-D estimate of 0.2–0.4 m/day.

### Things to verify / tune on the first short run
- **Flux sign:** the immersed `top`-face flux convention is the one thing worth checking.
  Expect the near-ice layer to trend toward the freezing point (cooling) and freshen. If
  it does the opposite, flip the sign of the returns in `melt_heat_flux`/`melt_salt_flux`.
- **Keel-flank melt:** v1 applies melt only on downward-facing ice (`top=`), not on the
  sloping keel sides (east/west immersed faces), because those faces can't be told apart
  from sea-floor faces without tagging. That tagging is the boundary-parameterization
  refinement your proposal (Sec. 5.2) earmarks for development.
- **u★ floor (`u★min`)** crudely stands in for residual convective exchange so melt
  doesn't vanish at zero shear; the buoyancy-vs-shear transition is itself a science
  question. Adjust or remove as you calibrate.
- **Closure:** kept as constant `ScalarDiffusivity(ν=κ=1e-4)` to match the cavity model;
  for a true 3-D LES you'd switch to an SGS closure (AMD / Smagorinsky).

## Tuning knobs
- **Stratification**: edit the cast (or supply a new `.mat`) and re-run `prepare_inputs.py`;
  the fit lands in `ctd_fit_params.jl`.
- **Throughflow / sponge** (in the `let` block of `landfast.jl`): `v∞` (offshore
  along-shore current target, 0.20 m/s), `τ_nudge` (relaxation timescale), `sponge_width`
  (Gaussian half-width of the offshore nudging region). Lower `τ_nudge` ⇒ stiffer sponge;
  widen `sponge_width` to push the imposed current further shoreward.
- **Geometry**: swap the `.mat` transect, or use `make_landfast_csv.py` for an idealized one.
