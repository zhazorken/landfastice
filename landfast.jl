if ("PBS_JOBID" in keys(ENV))  @info "Job ID" ENV["PBS_JOBID"] end # Print job ID if this is a PBS simulation
# Set up the environment ONCE from the shell (do not uncomment here):
#     julia --project -e 'using Pkg; Pkg.instantiate()'
# Leave this commented. Running Pkg.instantiate() on every launch is slow, and doing it
# against a Manifest.toml from a different Julia version errors (e.g. KeyError
# "GPUArraysCore"). This stack needs Julia >= 1.10; see NOTES.md "Testing on CPU first".
#versioninfo()
#
# =====================================================================================
#  Coastal high-resolution LES of ocean circulation beneath LANDFAST sea ice
#  (offshore of Utqiagvik). Adapted from the Antarctic ice-shelf-cavity model
#  `icecavity.jl`. Same 2-D (x–z, flat-in-y) immersed-boundary nonhydrostatic setup;
#  the differences are length scales, hemisphere (Coriolis), a two-layer Arctic
#  stratification, an offshore inflow, and a three-equation melt parameterization at
#  the ice underside.
#
#  Geometry orientation:
#    x = 0   shoreward  (closed western coast wall),  shallow
#    x = Lx  offshore landfast-ice edge (eastern OPEN boundary), deep — warm/salty
#            Atlantic-origin water enters here and penetrates shoreward under the keels.
# =====================================================================================
using ArgParse
using Oceananigans
using Oceananigans: on_architecture
using Oceananigans.Units
using Oceananigans.Fields: @compute
using Oceananigans.Solvers: ConjugateGradientPoissonSolver
using Oceananigans: prettytime

# CUDA is optional — only needed for GPU runs. Wrapping the import lets you instantiate
# and run on a CPU-only machine (e.g. a laptop) without the CUDA stack installed.
const CUDA_LOADED = try
    @eval import CUDA
    true
catch err
    @warn "CUDA not loaded — CPU only." exception=(err, catch_backtrace())
    false
end
gpu_functional() = CUDA_LOADED && CUDA.functional()

using Interpolations: LinearInterpolation, Flat as FlatBC   # alias: avoid clashing with Oceananigans.Flat (topology)
using Statistics: mean
using Printf

#+++ Parse initial arguments
"Returns a dictionary of command line arguments."
function parse_command_line_arguments()
    settings = ArgParseSettings()
    @add_arg_table! settings begin

        "--simname"
            help = "Simulation name for output"
            default = "landfast"
            arg_type = String

        "--arch"
            help = "Architecture: auto (GPU if available, else CPU), cpu, or gpu"
            default = "auto"
            arg_type = String

        "--aspect"
            help = "Horizontal-to-vertical grid aspect ratio (Δx = aspect·Δz)"
            default = 10.0          # 3 m / 0.3 m  (proposal target resolution)
            arg_type = Float64

        "--dz"
            help = "Vertical grid spacing in meters"
            default = 0.3           # proposal target: 0.3 m vertical resolution
            arg_type = Float64      # (was Int in icecavity.jl — needs to be Float for 0.3)

        "--stop_time"
            help = "Simulation stop time in DAYS"
            default = 2.0           # proposal target run is ~1 week; 2 d is a quick test
            arg_type = Float64

        "--output_interval"
            help = "Output interval in MINUTES"
            default = 30.0
            arg_type = Float64

        "--max_dt"
            help = "Maximum time step in SECONDS (CFL-limited; keep small, ~1-5 s)"
            default = 2.0
            arg_type = Float64

        "--nu"
            help = "Constant viscosity = diffusivity [m^2/s]. Lower (e.g. 1e-5 or 0) ⇒ less"*
                   " dissipation, closer to eddying (WENO supplies grid-scale dissipation)."
            default = 1e-4
            arg_type = Float64

        "--checkpoint_interval"
            help = "Checkpoint cadence in DAYS (full model state, for resuming)"
            default = 0.5
            arg_type = Float64

        "--pickup"
            help = "Resume from the latest checkpoint in checkpoints/ instead of starting at t=0"
            action = :store_true

        "--bathymetry"
            help = "Geometry CSV in data/ (columns x_km, bathy, topo)"
            default = "landfast_geometry.csv"
            arg_type = String

    end
    return parse_args(settings, as_symbols=true)
end

params = (; parse_command_line_arguments()...)
rundir = @__DIR__
#---

#+++ Figure out architecture
arch = if params.arch == "cpu"
    CPU()
elseif params.arch == "gpu"
    GPU()
elseif gpu_functional()
    GPU()
else
    CPU()
end
@info "Starting simulation $(params.simname) with dz=$(params.dz) on $arch (--arch=$(params.arch))\n"
#---

#+++ Get bathymetry file and secondary simulation parameters
# Resolve helper files whether they live in scripts/ (cluster repo layout) or alongside
# this file (flat folder). The data CSVs are resolved the same way inside read_bathymetry.jl.
locate(name) = (p = joinpath(@__DIR__, "scripts", name); isfile(p) ? p : joinpath(@__DIR__, name))
include(locate("read_bathymetry.jl"))          # unchanged from the cavity project
include(locate("utils.jl"))                    # unchanged from the cavity project
include(locate("melt_parameterization.jl"))    # 3-equation ice–ocean melt
include(locate("ctd_fit_params.jl"))           # stratification consts from the CTD cast

bathymetry = get_bathymetry_from(params.bathymetry)

top_interp = LinearInterpolation(bathymetry.x, bathymetry.top, extrapolation_bc=FlatBC())       # ice base z(x)
bottom_interp = LinearInterpolation(bathymetry.x, bathymetry.bottom, extrapolation_bc=FlatBC()) # sea floor z(x)

let
    #+++ Geometry
    Lx = maximum(bathymetry.x)
    zᵇ, zᵗ = (minimum(bathymetry.bottom), maximum(bathymetry.top))
    Lz = zᵗ - zᵇ
    #---

    #+++ Simulation size
    Nx = max(ceil(Int, Lx / (params.aspect * params.dz)), 5)
    Nz = max(ceil(Int, Lz / params.dz), 2)

    Nx = closest_factor_number((2, 3, 5), Nx)
    Nz = closest_factor_number((2, 3, 5), Nz)
    N_total = Nx * Nz
    #---

    #+++ Dynamically-relevant secondary parameters
    f = FPlane(latitude=+71.3).f      # Utqiagvik, Alaska (Northern Hemisphere ⇒ f > 0)
    N² = 2.0e-2/second^2              # representative INTERFACIAL N² (only used to size Δt);
                                      # the actual profile is the two-layer state set below.
    #---

    #+++ Scales
    T_inertial = 2π / f
    z₀ = 0.01meters                   # under-ice / sea-bed roughness length
                                      # (icecavity.jl used 0.1 m at Δz=2 m; at Δz=0.3 m a
                                      #  smaller z₀ keeps the log-layer drag well-posed)
    #---

    global params = merge(params, Base.@locals)
end
#---

#+++ Base grid
grid_base = RectilinearGrid(arch; topology = (Bounded, Flat, Bounded),
                            size = (params.Nx, params.Nz),
                            x = (0, params.Lx), z = (params.zᵇ, params.zᵗ))
@info grid_base
#---

#+++ Immersed boundary
# 0 = ocean (between sea floor and ice base); 1 = solid (ice above, sea floor below)
cavity_mask(x, z) = ifelse((z > bottom_interp(x)) & (z < top_interp(x)), 0, 1)
GFB = GridFittedBoundary(cavity_mask)

grid = ImmersedBoundaryGrid(grid_base, GFB)
@info grid
#---

#+++ Drag (Implemented as in https://doi.org/10.1029/2005WR004685)
z₁ = minimum_zspacing(grid_base, Center(), Center(), Center())/2
@info "Using z₁ =" z₁

const κᵛᵏ = 0.4 # von Karman constant
params = (; params..., c_dz = (κᵛᵏ / log(z₁/params.z₀))^2) # quadratic drag coefficient
@info "Defining momentum BCs with Cᴰ (x, y, z) =" params.c_dz

# Quadratic drag uses the FULL speed |U| = √(u²+v²+w²) and is applied to all three
# components — including the along-shore v, which is the dominant flow here. Omitting v
# (as in the original cavity model, where v was secondary) makes the drag ~40× too weak
# and leaves the keels/ice frictionless against the throughflow, so no boundary-layer
# shear or secondary circulation develops.
@inline _spd(u, v, w) = √(u^2 + v^2 + w^2)
@inline τᵘ_drag(x, z, t, u, v, w, p) = -p.Cᴰ * u * _spd(u, v, w)
@inline τᵛ_drag(x, z, t, u, v, w, p) = -p.Cᴰ * v * _spd(u, v, w)
@inline τʷ_drag(x, z, t, u, v, w, p) = -p.Cᴰ * w * _spd(u, v, w)

τᵘ = FluxBoundaryCondition(τᵘ_drag, field_dependencies=(:u, :v, :w), parameters=(; Cᴰ = params.c_dz))
τᵛ = FluxBoundaryCondition(τᵛ_drag, field_dependencies=(:u, :v, :w), parameters=(; Cᴰ = params.c_dz))
τʷ = FluxBoundaryCondition(τʷ_drag, field_dependencies=(:u, :v, :w), parameters=(; Cᴰ = params.c_dz))
#---

#+++ Arctic water-mass structure from the CTD cast (sample_ctd_profile.mat)
#    Cool, fresh Pacific/winter water over warm, salty Atlantic-origin water. The
#    GPU-safe analytic fit  f(z) = a + b·z + c·tanh((z − z0)/h)  was produced by
#    prepare_inputs.py (consts in scripts/ctd_fit_params.jl). z is clamped to the
#    measured cast range so the linear term is not extrapolated past the deepest sample.
eos = LinearEquationOfState()   # polar α is smaller than this default; salinity dominates
                                # the stratification here, so the column is stably stratified
buoyancy_formulation = SeawaterBuoyancy(equation_of_state=eos)

let
    v∞           = 0.20    # m/s  outer-ocean along-shore throughflow target (plane-normal, +y)
    τ_nudge      = 15minutes  # relaxation timescale toward v∞ in the offshore sponge
    sponge_width = 400.0   # m    Gaussian half-width of the offshore (open-ocean) nudging region
    global params = merge(params, Base.@locals)
end

@inline _zc(z) = clamp(z, z_cast_min, z_cast_max)
@inline T_profile(z) = (zc = _zc(z); aT + bT*zc + cT*tanh((zc - z0T)/hT))
@inline S_profile(z) = (zc = _zc(z); aS + bS*zc + cS*tanh((zc - z0S)/hS))

T₀(z) = T_profile(z);  T₀(x, z) = T_profile(z)   # signatures for set!
S₀(z) = S_profile(z);  S₀(x, z) = S_profile(z)
Tᵉ(z, t) = T_profile(z)                          # eastern (offshore) inflow profile
Sᵉ(z, t) = S_profile(z)
#---

#+++ Boundary conditions
# Momentum: quadratic drag on ALL immersed faces (ice underside + sea floor). The eastern
# (offshore) boundary is open/radiating with zero mean cross-shore velocity — the flow is
# driven by the along-shore throughflow (v) maintained by the offshore sponge (see below),
# not by a prescribed cross-shore inflow.
u_bcs = FieldBoundaryConditions(immersed = τᵘ,
                                east = OpenBoundaryCondition(0,
                                          scheme = PerturbationAdvection(inflow_timescale=10minutes)))
v_bcs = FieldBoundaryConditions(immersed = τᵛ)   # drag on the dominant along-shore flow
w_bcs = FieldBoundaryConditions(immersed = τʷ)

# Tracers: three-equation melt flux on the ice underside (`top` immersed faces) and the
# inflowing two-layer profiles prescribed at the eastern open boundary.
T_melt = FluxBoundaryCondition(melt_heat_flux, field_dependencies=(:u, :v, :w, :T, :S), parameters=(; Cᴰ = params.c_dz))
S_melt = FluxBoundaryCondition(melt_salt_flux, field_dependencies=(:u, :v, :w, :T, :S), parameters=(; Cᴰ = params.c_dz))

T_bcs = FieldBoundaryConditions(immersed = ImmersedBoundaryCondition(top = T_melt),
                                east = ValueBoundaryCondition(Tᵉ))
S_bcs = FieldBoundaryConditions(immersed = ImmersedBoundaryCondition(top = S_melt),
                                east = ValueBoundaryCondition(Sᵉ))
#---

#+++ Offshore "outer-ocean" nudging (sponge)
# Relax the along-shore velocity v toward the open-ocean throughflow v∞ inside a Gaussian
# region centred on the offshore (east) boundary. This imposes the large-scale current at
# the open-ocean side and lets it penetrate shoreward, where ridge keels and drag obstruct
# it — directly the setup for "how far does ocean variability reach under the ice?" (Q 5.3.1).
#
# NOTE: the grid is Flat in y, so Relaxation calls the mask with (x, z) — a 2-arg function.
# (Oceananigans' built-in GaussianMask only has a 3-arg (x,y,z) method, so we roll our own.)
# Constants are captured in a `let` so the closure is isbits and works on CPU and GPU.
offshore_sponge_mask = let xc = params.Lx, w = params.sponge_width
    (x, z) -> exp(-(x - xc)^2 / (2 * w^2))
end
# Relax v toward the throughflow and u toward 0 in the offshore region: this both imposes
# the open-ocean current and acts as an absorbing layer that damps cross-shore noise
# radiating out of the keel field toward the open boundary.
v_sponge = Relaxation(rate = 1/params.τ_nudge, mask = offshore_sponge_mask, target = params.v∞)
u_sponge = Relaxation(rate = 1/params.τ_nudge, mask = offshore_sponge_mask, target = 0)
#---

#+++ Model setup
coriolis = FPlane(; params.f)
model = NonhydrostaticModel(grid;
                            buoyancy = buoyancy_formulation,
                            coriolis,
                            advection = WENO(order=5),
                            tracers = (:T, :S),
                            closure = params.nu > 0 ? ScalarDiffusivity(ν=params.nu, κ=params.nu) : nothing,
                            forcing = (u = u_sponge, v = v_sponge),
                            pressure_solver = ConjugateGradientPoissonSolver(grid, maxiter=20),
                            boundary_conditions = (u=u_bcs, v=v_bcs, w=w_bcs, T=T_bcs, S=S_bcs))

# Initial condition: two-layer T,S from the cast; along-shore throughflow seeded at v∞ so
# spin-up is quick (the sponge then holds the offshore value); tiny w kick breaks symmetry.
set!(model, T=T₀, S=S₀, v=params.v∞, w=(x, z) -> 1e-4 * randn())
#---

#+++ Simulation setup
stop_time = params.stop_time * days
# Initial time step [s]. The TimeStepWizard adapts it from here using the advective CFL.
# NOTE: on a Flat-y grid the along-shore throughflow v does NOT enter the CFL (there is no
# y grid spacing), so Δt is governed by the cross-shore u and vertical w — which are tiny
# during spin-up. We therefore start at a sensible value rather than the (far smaller)
# internal-wave estimate, so the wizard doesn't waste many steps crawling Δt upward.
Δt = 0.2
simulation = Simulation(model; Δt, stop_time)

wizard = TimeStepWizard(cfl=0.5, max_change=1.1, max_Δt=params.max_dt)
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(5))

#+++ Progress messenger
using Oceanostics.ProgressMessengers
walltime_per_timestep = StepDuration(with_prefix=false) # This needs to instantiated here, and not in the function below
walltime = Walltime()
progress(simulation) = @info (PercentageProgress(with_prefix=false, with_units=false)
                              + walltime + MaxVelocities()
                              + TimeStep() + "CFL = " * AdvectiveCFLNumber(with_prefix=false)
                              + "step dur = " * walltime_per_timestep)(simulation)
simulation.callbacks[:progress] = Callback(progress, IterationInterval(40))
#---
#---

#+++ Plotting
animations_dir = joinpath(rundir, "anims")
mkpath(animations_dir)

u, v, w = model.velocities
T, S = model.tracers

using CairoMakie
fig = Figure(size = (2400, 700));

xz_axis_kwargs = (
    xlabel = "cross-shore distance (m)",
    ylabel = "depth (m)",
    xgridvisible = false,
    ygridvisible = false,
)

ax_0 = Axis(fig[1, 1:7])
ax_1 = Axis(fig[1, 1]; title = "u (cross-shore)", xz_axis_kwargs...)
ax_v = Axis(fig[1, 3]; title = "v (along-shore throughflow)", xz_axis_kwargs...)
ax_2 = Axis(fig[1, 5]; title = "w (vertical)", xz_axis_kwargs...)
ax_3 = Axis(fig[2, 1]; title = "Temperature", xz_axis_kwargs...)
ax_4 = Axis(fig[2, 3]; title = "Salinity", xz_axis_kwargs...)
linkaxes!(ax_1, ax_v, ax_2, ax_3, ax_4)
hideydecorations!(ax_v)
hideydecorations!(ax_2)
hideydecorations!(ax_4)

u_scale = 0.1
w_scale = 3e-3            # w is genuinely small (stratified, gently forced); tighten the
                         # colour range so keel-deflection / convective structure is visible
v_scale = 1.25 * params.v∞
T_cold, T_warm = T_profile(params.zᵗ), T_profile(params.zᵇ)   # cold/fresh top, warm/salty bottom
S_fresh, S_salty = S_profile(params.zᵗ), S_profile(params.zᵇ)

@compute u_slc = Field(Field(u + 0))
@compute v_slc = Field(Field(v + 0))
@compute w_slc = Field(Field(w + 0))
@compute T_slc = Field(Field(T + 0))
@compute S_slc = Field(Field(S + 0))

function update_plot!(sim)
    hm_u = heatmap!(fig[1, 1], u_slc, colorrange=(-u_scale, u_scale), colormap=:balance, nan_color=:gray)
    hm_v = heatmap!(fig[1, 3], v_slc, colorrange=(0, v_scale), colormap=:speed, nan_color=:gray)
    hm_w = heatmap!(fig[1, 5], w_slc, colorrange=(-w_scale, w_scale), colormap=:balance, nan_color=:gray)
    hm_T = heatmap!(fig[2, 1], T_slc, colorrange=(T_cold, T_warm), colormap=:thermal, nan_color=:gray)
    hm_S = heatmap!(fig[2, 3], S_slc, colorrange=(S_fresh, S_salty), colormap=:lajolla, nan_color=:gray)

    if simulation.model.clock.iteration == 0
        Colorbar(fig[1, 2], hm_u, label="m/s")
        Colorbar(fig[1, 4], hm_v, label="m/s")
        Colorbar(fig[1, 6], hm_w, label="m/s")
        Colorbar(fig[2, 2], hm_T, label="°C")
        Colorbar(fig[2, 4], hm_S, label="psu")
    end

    time = sim.model.clock.time
    title = "Time = $(@sprintf "%s" prettytime(time)) = $(@sprintf "%.3g" time/params.T_inertial) Inertial periods"
    ax_0.title = title

    recordframe!(io)
end
resize_to_layout!(fig) # Resize figure after everything is done to it, but before recording

io = VideoStream(fig, format="mp4", framerate=12, compression=20)
update_plot!(simulation)
add_callback!(simulation, update_plot!, TimeInterval(params.output_interval * minutes))
#---

#+++ Output setup
outputs = fields(model)
output_dir = joinpath(rundir, "output")
mkpath(output_dir)

using NCDatasets
simulation.output_writers[:fields] = NetCDFWriter(
    model, outputs;
    filename = joinpath(output_dir, params.simname),
    schedule = TimeInterval(params.output_interval * minutes),
    overwrite_existing = !params.pickup      # fresh run overwrites; a --pickup run appends
)

# Full-state checkpoints for resuming a long run. On a crash/interrupt, relaunch the SAME
# command with --pickup to continue from the latest checkpoint instead of t=0.
checkpoint_dir = joinpath(rundir, "checkpoints")
mkpath(checkpoint_dir)
simulation.output_writers[:checkpointer] = Checkpointer(
    model;
    schedule = TimeInterval(params.checkpoint_interval * days),
    dir = checkpoint_dir,
    prefix = params.simname,
    cleanup = false                          # keep all checkpoints (small; safe if newest is truncated)
)
#---

@info "Starting simulation..." pickup=params.pickup
run!(simulation; pickup=params.pickup)

surface_animation_path = joinpath(animations_dir, "$(params.simname).mp4")
save(surface_animation_path, io)
