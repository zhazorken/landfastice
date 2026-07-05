% plot_landfast.m
% MATLAB version of plot_landfast.py: cross-shore sections of u, v, T and S at the last
% output time, with the landfast ice and sea floor shaded grey. The solid region is
% reconstructed from the same geometry CSV the model read.
%
% Also dumps the latest .nc frame (u, v, w, T, S + coordinates + geometry) to
% output/<simname>_frame.mat.
%
% Requires R2020a+ (tiledlayout, exportgraphics). For older releases swap tiledlayout/
% nexttile for subplot and exportgraphics for print(gcf, ...).
%
% Usage:  run from the project root after a simulation, e.g.
%   >> plot_landfast

% Usage:  >> plot_landfast                       (defaults to 'landfast')
%   or:   >> simname = 'cputest'; plot_landfast   (set the run name first)
if ~exist('simname', 'var') || isempty(simname), simname = 'landfast'; end

ncfile   = fullfile('output', [simname '.nc']);
if ~isfile(ncfile)
    error('%s not found. Set the run name first, e.g.  simname = ''cputest''; plot_landfast', ncfile);
end
csvfile  = 'landfast_geometry.csv';
if ~isfile(csvfile), csvfile = fullfile('data', 'landfast_geometry.csv'); end

% --- geometry (same source of truth as the model) ---
geom    = readtable(csvfile);
gx      = geom.x_km * 1e3;          % km -> m
icebase = geom.topo;               % z(x) of the ice underside
seafloor= geom.bathy;              % z(x) of the sea floor

% --- display options ---
ICE_CLAMP_T         = -1.5;    % clamp ice-adjacent water cells: T [°C]   (NaN to disable)
ICE_CLAMP_S         = 32.5;    % clamp ice-adjacent water cells: S [psu]  (NaN to disable)
ICE_CLAMP_CELLS     = 2;       % how many cells below the ice to clamp
OUTLIER_T           = 0.6;     % replace T cells > this (°C) from local median; Inf to disable
OUTLIER_S           = 0.6;     % replace S cells > this (psu) from local median; Inf to disable
OUTLIER_K           = 1;       % neighbourhood half-width for the outlier median
SMOOTH_CELLS        = 0;       % horizontal median half-width for T,S (0 = off)
VSMOOTH_CELLS       = 2;       % vertical moving-average half-width for T,S (0=off; 2->5pt, 1->3pt)
V_TAPER_WIDTH       = 300.0;   % m; smoothly taper v→0 over the shoreward-most this-many m (0 disables)

% --- panels: variable, colormap, colour-limit mode, label ---
vars   = {'u',       'v',          'T',                'S'};
cmaps  = {bwr(256),  winter(256),  hot(256),           parula(256)};
labels = {'u (m/s)', 'v (m/s)',    'T (^{\circ}C)',    'S (psu)'};
clims  = {'sym',     'minmax',     'minmax',           [31 35]};

figure('Color','w','Position',[100 100 900 950]);
tl = tiledlayout(numel(vars), 1, 'TileSpacing','compact', 'Padding','compact');

for k = 1:numel(vars)
    [data, x, z] = read_section(ncfile, vars{k});   % data oriented as (z, x)

    % solid mask on this variable's own grid
    topx = interp1(gx, icebase,  x, 'linear', 'extrap');
    botx = interp1(gx, seafloor, x, 'linear', 'extrap');
    Z    = repmat(z(:), 1, numel(x));
    mask = (Z > topx(:)') | (Z < botx(:)');
    data(mask) = NaN;                             % NaN solid first so medians ignore it
    if strcmp(vars{k}, 'v') && V_TAPER_WIDTH > 0
        t = min(max(x(:)' / V_TAPER_WIDTH, 0), 1);
        taper = t.^2 .* (3 - 2*t);                % smoothstep: 0 at coast → 1 at V_TAPER_WIDTH
        data = data .* repmat(taper, numel(z), 1); % solid stays NaN
    end
    if strcmp(vars{k}, 'T') && ~isnan(ICE_CLAMP_T)
        data(ice_adjacent(mask, ICE_CLAMP_CELLS)) = ICE_CLAMP_T;
        data = outlier_despeckle(data, OUTLIER_T, OUTLIER_K);
    elseif strcmp(vars{k}, 'S') && ~isnan(ICE_CLAMP_S)
        data(ice_adjacent(mask, ICE_CLAMP_CELLS)) = ICE_CLAMP_S;
        data = outlier_despeckle(data, OUTLIER_S, OUTLIER_K);
    end
    if SMOOTH_CELLS > 0 && (strcmp(vars{k},'T') || strcmp(vars{k},'S'))
        data = hmedian(data, SMOOTH_CELLS);
    end
    if VSMOOTH_CELLS > 0 && (strcmp(vars{k},'T') || strcmp(vars{k},'S'))
        data = vsmooth(data, VSMOOTH_CELLS);
    end
    data(mask) = NaN;

    ax = nexttile;
    h = imagesc(x, z, data);
    set(h, 'AlphaData', ~isnan(data));          % NaN (solid) -> show axes colour
    set(ax, 'YDir', 'normal', 'Color', [0.6 0.6 0.6]);
    colormap(ax, cmaps{k});

    % colour limits
    cl = clims{k};
    if ischar(cl) && strcmp(cl, 'sym')
        q = prctile(abs(data(~isnan(data))), 98);
        caxis(ax, [-q q]);
    elseif ischar(cl) && strcmp(cl, 'minmax')
        caxis(ax, [min(data(:),[],'omitnan') max(data(:),[],'omitnan')]);
    else
        caxis(ax, cl);
    end

    cb = colorbar(ax); ylabel(cb, labels{k});
    ylabel(ax, 'z (m)');
    if k < numel(vars), set(ax, 'XTickLabel', []); end
end
xlabel(tl, 'cross-shore distance (m)   [0 = grounded-keel wall, right = offshore open boundary]');

exportgraphics(tl, fullfile('output', [simname '_section_matlab.png']), 'Resolution', 130);
exportgraphics(tl, fullfile('output', [simname '_section_matlab.pdf']));
fprintf('wrote output/%s_section_matlab.png / .pdf\n', simname);

% --- also dump the latest .nc frame to a .mat -----------------------------------
% Each field is saved oriented as (z, x) with its own staggered coordinates (u lives on
% x-faces, the rest on x-centres; all on z-centres), plus the geometry and frame time.
present = {ncinfo(ncfile).Variables.Name};
frame = struct('simname', simname);
for vn = {'u','v','w','T','S'}
    name = vn{1};
    if any(strcmp(present, name))
        [d, xx, zz] = read_section(ncfile, name);   % last time level, oriented (z, x)
        frame.(name)        = d;
        frame.([name '_x']) = xx;
        frame.([name '_z']) = zz;
    end
end
frame.geometry_x_m = gx;          % geometry sampled from the same CSV the model read
frame.icebase_z_m  = icebase;
frame.seafloor_z_m = seafloor;
try, tt = ncread(ncfile, 'time'); frame.time = tt(end); catch, end

matfile = fullfile('output', [simname '_frame.mat']);
save(matfile, '-struct', 'frame');   % each field becomes its own variable in the .mat
fprintf('wrote %s (variables: %s)\n', matfile, strjoin(fieldnames(frame)', ', '));

% ======================================================================= helpers

function [data, x, z] = read_section(ncfile, var)
% Read a variable, take the last time level, and orient it as (z, x).
    info  = ncinfo(ncfile, var);
    dnames = {info.Dimensions.Name};
    xi = find(startsWith(dnames, 'x'), 1);
    zi = find(startsWith(dnames, 'z'), 1);
    ti = find(strcmp(dnames, 'time'), 1);

    data = ncread(ncfile, var);                 % in file dimension order
    order = [zi xi];
    if ~isempty(ti), order = [order ti]; end
    data = permute(data, order);                % -> (z, x [, t])
    if ~isempty(ti), data = data(:, :, end); end % last snapshot

    x = ncread(ncfile, dnames{xi});
    z = ncread(ncfile, dnames{zi});
    x = x(:); z = z(:);
end

function adj = ice_adjacent(mask, k)
% Water cells with solid (ice/keel) within k cells ABOVE them (larger z index).
    adj = false(size(mask));
    for i = 1:k
        adj(1:end-i, :) = adj(1:end-i, :) | mask(1+i:end, :);
    end
    adj = adj & ~mask;
end

function b = outlier_despeckle(a, thresh, k)
% Replace cells deviating from their (2k+1)^2 neighbour-median by > thresh with that median.
    [nz, nx] = size(a);
    idx = 0; stack = nan(nz, nx, (2*k+1)^2 - 1);
    for dz = -k:k
        for dx = -k:k
            if dz == 0 && dx == 0, continue; end
            idx = idx + 1;
            stack(:, :, idx) = circshift(a, [dz, dx]);
        end
    end
    med = median(stack, 3, 'omitnan');
    bad = abs(a - med) > thresh;
    b = a; b(bad) = med(bad);
end

function b = vsmooth(a, k)
% NaN-aware vertical moving average over a (2k+1)-cell window.
    [nz, nx] = size(a); idx = 0; stack = nan(nz, nx, 2*k+1);
    for dz = -k:k
        idx = idx + 1;
        stack(:, :, idx) = circshift(a, [dz, 0]);
    end
    b = mean(stack, 3, 'omitnan');
end

function b = hmedian(a, k)
% NaN-aware horizontal median over a (2k+1)-cell window.
    [nz, nx] = size(a); b = a;
    for j = 1:nx
        lo = max(1, j-k); hi = min(nx, j+k);
        b(:, j) = median(a(:, lo:hi), 2, 'omitnan');
    end
end

function c = bwr(m)
% Simple blue–white–red diverging colormap with m levels.
    if nargin < 1, m = 256; end
    n = floor(m/2);
    up   = linspace(0, 1, n)';
    down = linspace(1, 0, n)';
    lower = [up, up, ones(n,1)];                 % blue -> white
    upper = [ones(n,1), down, down];             % white -> red
    c = [lower; ones(m-2*n,3); upper];
end
