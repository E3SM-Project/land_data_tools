# soil.py
# this module processes soil data for the landgen workflow
# the output is the complete set of soil data needed for landgen and elm
# all soil output data are static

# run() function is the main entry point for this module, and will be called by landgen.py

import multiprocessing as mp
import logging
from pathlib import Path
from .shared_data import SoilData
from . import landgen_io
from . import tools
import numpy as np
import os
import traceback
import time
import shutil
import tempfile

logger = logging.getLogger('landgen')

def _soil_process_star(args):
    """Module-level wrapper so imap_unordered can unpack the args tuple."""
    return soil_process(*args)

########## define some module-specific constants here

N_LEVSOI = 10   # soil layers (ELM layer depths) in the Li et al. and gravel sources

# Li et al. (global_1k_surface_parameter/SOIL) variables, regridded from 1 km
LI_KEYS = ('pct_sand', 'pct_clay', 'organic')

# Li et al. gap-fill values (same in all layers), treated as missing data: sand = clay = 100/3
# (Antarctica, much of >80N, scattered elsewhere); organic = 33.33, or 100/3 in Antarctica,
# also on pixels with real sand/clay (e.g. Peru coastal desert, Svalbard)
LI_TEXTURE_PLACEHOLDER = 100.0 / 3.0
LI_ORGANIC_PLACEHOLDERS = (33.33, 100.0 / 3.0)

# mksurfdata defaults (mksoilMod.F90): loam texture where there is no sand/clay data,
# and soil color/order class 15 where there is no data (soil order 0 = no soil, 16 = ocean)
# Source of defaults - E3SM/components/elm/tools/mksurfdata_map/src/mksurfdat.F90 - line 806
SAND_DEFAULT = 43.0
CLAY_DEFAULT = 18.0
SOIL_COLOR_FILL = 15.0
SOIL_ORDER_FILL = 15.0
N_SOIL_ORDER = 15

# coarse (0.5° / 5') mksurfdata sources, sampled at the cell centre like gdp in human.py
SAMPLED_KEYS = ('pct_grvl', 'soil_color', 'soil_order', 'erosion')

# Jia et al. 2025 500 m bare soil albedo (MODIS sinusoidal NetCDF tiles), regridded like Li et al.:
# output attribute -> source variables (vis, nir); black-sky = direct, white-sky = diffuse
ALBEDO_VARS = {'alb_soil_dir': ('bsa_vis', 'bsa_nir'), 'alb_soil_dif': ('wsa_vis', 'wsa_nir')}
ALBEDO_FRAC_VAR = 'fractional_cover'
ALBEDO_SRC_VARS = [v for pair in ALBEDO_VARS.values() for v in pair] + [ALBEDO_FRAC_VAR]
ALBEDO_OUT_VARS = list(ALBEDO_VARS) + ['frac_bare_soil']

REQUIRED_SOURCES = LI_KEYS + SAMPLED_KEYS + ('albedo',)

########## define helper functions for soil run() here

#--------------------------------------------------------------------------
def _sample_source(source_data_path, src, var, ll_limits, cell_lat, cell_lon):
    """Read `var` for this chunk and take the source pixel containing each cell centre.
    Returns (n_cells,) for 2-D sources or (n_cells, n_lev) for (lev, lat, lon) sources.
    """
    # an absolute src['path'] overrides source_data_path in the Path join
    data = landgen_io.read_netcdf_ll(None, source_data_path / src['path'] / src['name'], [var], ll_limits)
    field = data[var]
    if field.ndim == 2:
        return landgen_io.sample_latlon_at_points(field, data['lat'], data['lon'], cell_lat, cell_lon)
    return np.stack([landgen_io.sample_latlon_at_points(field[k], data['lat'], data['lon'], cell_lat, cell_lon)
                     for k in range(field.shape[0])], axis=1)

##### soil_process()

## arguments
# sources: dictionary of source data (path, name, variable/variables) for each soil variable
# com_config_dict: the shared dictionary for the common parameters for all modules
# ll_limits: (min_lat, max_lat, min_lon, max_lon) tight vertex bounding box of this chunk
# row_indices: 0-based row indices into out_grid_data arrays for the cells in this chunk
# (out_grid_data is set once per worker by the pool initializer, see tools.init_worker_grid)

## output
# chunk SoilData object with cell_idx and all soil variables populated

def soil_process(sources, com_config_dict, ll_limits, row_indices):
    """Compute regridded soil data for one spatial chunk.
    Each worker reads its own source data (simple starmap approach like landcover.py).
    """
    t0 = time.time()
    try:
        return _soil_process_impl(sources, com_config_dict, ll_limits, row_indices)
    except Exception:
        print(f"ERROR in soil_process chunk {ll_limits}:\n{traceback.format_exc()}", flush=True)
        raise
    finally:
        elapsed = time.time() - t0
        print(f"  chunk {ll_limits}: {elapsed:.1f}s", flush=True)

def _soil_process_impl(sources, com_config_dict, ll_limits, row_indices):
    """Worker implementation: reads source data, regrids/samples it, returns chunk SoilData."""
    out_grid_data = tools.worker_grid()

    # each worker writes its temp files to a unique subdirectory to avoid collisions
    scratch_base = os.environ.get('SCRATCH') or os.environ.get('TMPDIR') or tempfile.gettempdir()
    tmp_dir = Path(tempfile.mkdtemp(dir=scratch_base, prefix='soil_'))

    # keep uraster's intermediate files and logs in the worker-local tmp_dir
    os.chdir(tmp_dir)
    tools.redirect_uraster_logs(tmp_dir)

    source_data_path = Path(com_config_dict['source_data_path'])

    rows = np.asarray(row_indices)
    n_chunk_cells = len(rows)
    chunk_soil_data = SoilData()
    chunk_soil_data.cell_idx = np.array(row_indices, dtype=np.int64)

    try:
        mesh_file = tmp_dir / 'mesh.fgb'
        landgen_io.write_mesh_to_flatgeobuf(out_grid_data, mesh_file, row_indices)

        # --- Li et al. 1-km sand, clay, organic: regrid each layer (as canopy height in veg_char.py) ---
        # _FillValue (-9999, ocean/no data) pixels are decoded to NaN by xarray and skipped by uraster
        li_data = {}
        for key in LI_KEYS:
            src = sources[key]
            src_data = landgen_io.read_netcdf_ll(None, source_data_path / src['path'] / src['name'],
                                                 [src['variable']], ll_limits)
            li_data[key] = src_data[src['variable']]
            li_lat, li_lon = src_data['lat'], src_data['lon']
            if li_data[key].shape[0] != N_LEVSOI:
                raise ValueError(f"soil: {key} source has {li_data[key].shape[0]} layers, expected {N_LEVSOI}")

        # mask gap-fill pixels (placeholder in all layers); texture and organic are masked separately
        texture_ph = np.all(np.isclose(li_data['pct_sand'], LI_TEXTURE_PLACEHOLDER, atol=1e-3) &
                            np.isclose(li_data['pct_clay'], LI_TEXTURE_PLACEHOLDER, atol=1e-3), axis=0)
        organic_ph = np.zeros(texture_ph.shape, dtype=bool)
        for value in LI_ORGANIC_PLACEHOLDERS:
            organic_ph |= np.all(np.isclose(li_data['organic'], value, atol=1e-3), axis=0)
        placeholder = {'pct_sand': texture_ph, 'pct_clay': texture_ph, 'organic': organic_ph}

        for key in LI_KEYS:
            li_data[key][:, placeholder[key]] = np.nan
            regridded = np.zeros((n_chunk_cells, N_LEVSOI), dtype=np.float64)
            for lev in range(N_LEVSOI):
                src_tif = tmp_dir / f"{key}_{lev}.tif"
                landgen_io.write_latlon_to_geotiff(li_data[key][lev], li_lat, li_lon, ll_limits, src_tif)
                regridded[:, lev] = landgen_io.regrid_to_mesh(
                    mesh_file, {f"{key}_{lev}": src_tif},
                    row_indices, out_grid_data,
                    out_type='data'
                )
            # cells with no valid source pixels come back from uraster as 0 (or NaN)
            setattr(chunk_soil_data, key, np.nan_to_num(regridded, nan=0.0))
        del li_data, placeholder

        # no sand/clay data (sand + clay = 0, never true for real data): use loam, as mksurfdata does;
        # ELM aborts if sand + clay is zero in some layers but not all
        no_texture = (chunk_soil_data.pct_sand + chunk_soil_data.pct_clay) == 0.0
        chunk_soil_data.pct_sand[no_texture] = SAND_DEFAULT
        chunk_soil_data.pct_clay[no_texture] = CLAY_DEFAULT

        # --- coarse mksurfdata sources: take the source pixel containing each cell centre (as gdp in human.py) ---
        cell_lat = out_grid_data.lat_cen[rows]
        cell_lon = out_grid_data.lon_cen[rows]

        # gravel: 5' and 10 layers
        src = sources['pct_grvl']
        pct_grvl = _sample_source(source_data_path, src, src['variable'], ll_limits, cell_lat, cell_lon)
        if pct_grvl.shape[1] != N_LEVSOI:
            raise ValueError(f"soil: pct_grvl source has {pct_grvl.shape[1]} layers, expected {N_LEVSOI}")
        chunk_soil_data.pct_grvl = np.nan_to_num(pct_grvl, nan=0.0)

        # soil color (1-20): ocean fill (NaN) or 0 -> 15
        src = sources['soil_color']
        soil_color = _sample_source(source_data_path, src, src['variable'], ll_limits, cell_lat, cell_lon)
        soil_color[~np.isfinite(soil_color) | (soil_color < 1)] = SOIL_COLOR_FILL
        chunk_soil_data.soil_color = soil_color

        # soil order (1-15): 0 (no soil, e.g. ice) and 16 (ocean) -> 15
        src = sources['soil_order']
        soil_order = _sample_source(source_data_path, src, src['variable'], ll_limits, cell_lat, cell_lon)
        soil_order[~np.isfinite(soil_order) | (soil_order < 1) | (soil_order > N_SOIL_ORDER)] = SOIL_ORDER_FILL
        chunk_soil_data.soil_order = soil_order

        # erosion parameters: one file, several variables; SoilData attribute = lower-case source name
        src = sources['erosion']
        for var in src['variables']:
            erosion = _sample_source(source_data_path, src, var, ll_limits, cell_lat, cell_lon)
            setattr(chunk_soil_data, var.lower(), np.nan_to_num(erosion, nan=0.0))

        # --- Jia et al. 500 m bare soil albedo and cover: mosaic the MODIS tiles, then regrid ---
        # no tiles north of ~70N or over ocean; cells without data stay NaN (filled at the ELM merge)
        src = sources['albedo']
        alb_tifs = landgen_io.read_modis_tiles_nc_ll_to_geotiff(
            source_data_path / src['path'] / src['name'], ALBEDO_SRC_VARS, ll_limits, tmp_dir,
            layer=src.get('component', 0), transposed_tiles=src.get('transposed_tiles'))
        if alb_tifs:
            alb = {var: landgen_io.regrid_to_mesh(mesh_file, {var: alb_tifs[var]}, row_indices, out_grid_data,
                                                  out_type='data', fill=np.nan)
                   for var in ALBEDO_SRC_VARS}
            # albedo is never 0, so 0 also means no data; cover is set missing wherever albedo is
            no_alb = ~(alb['wsa_vis'] > 0)
            for out_name, (vis, nir) in ALBEDO_VARS.items():
                albedo = np.stack([alb[vis], alb[nir]], axis=1)
                albedo[no_alb] = np.nan
                setattr(chunk_soil_data, out_name, albedo)
            alb[ALBEDO_FRAC_VAR][no_alb] = np.nan
            chunk_soil_data.frac_bare_soil = alb[ALBEDO_FRAC_VAR]

        return chunk_soil_data

    finally:
        # Clean up temp files
        shutil.rmtree(tmp_dir, ignore_errors=True)


########## run()

## arguments
## these first ones are module-specific parameters that are set in the config file
# active: true = module is run, false = module is skipped
# out_fname: output filename for the module
# sources: dictionary of source data (path, name, variable) for each soil variable;
#    'erosion' gives a 'variables' list instead of 'variable';
#    'albedo' gives a tile file name with '{tile}' and a 'component' (0 = bare soil), variables are fixed here;
#    its optional 'transposed_tiles' lists, per variable, tiles stored with rows and columns swapped;
#    path may be absolute or relative to source_data_path
# decomp_box_size_degrees: the size of the decomposition box in degrees for parallel processing
## these are general parameters for all modules that are set in the config file
# com_config_dict: the shared dictionary for the common parameters for all modules
#    (start_year, end_year, source_data_path, landgen_grid_path, out_path)
# out_grid_data: the shared data structure for the landgen grid data

## output
# one static netcdf file in out_path, e.g. landgen_soil.nc

def run(active, out_fname, sources=None, decomp_box_size_degrees=10, com_config_dict=None, out_grid_data=None):
    if active is False:
        logger.info("Skipping soil module")
        return

    # check sources before allocating or starting workers
    missing = [k for k in REQUIRED_SOURCES if not sources or k not in sources]
    if missing:
        raise KeyError(f"soil.run: 'sources' entries {missing} must be set in the soil module params in the config file")
    erosion_vars = [v.lower() for v in sources['erosion'].get('variables', [])]
    unknown = [v for v in erosion_vars if not hasattr(SoilData(), v)]
    if not erosion_vars or unknown:
        raise KeyError(f"soil.run: 'erosion' needs a 'variables' list matching SoilData attributes; unknown: {unknown}")
    # chunks without tiles give NaN albedo, so a wrong path or file name must fail here, not silently
    alb_pattern = Path(com_config_dict['source_data_path']) / sources['albedo']['path'] / sources['albedo']['name']
    if '{tile}' not in alb_pattern.name:
        raise ValueError(f"soil.run: albedo 'name' must contain '{{tile}}' in place of hHHvVV: {alb_pattern.name}")
    if not any(alb_pattern.parent.glob(alb_pattern.name.replace('{tile}', 'h[0-3][0-9]v[0-1][0-9]'))):
        raise FileNotFoundError(f"soil.run: no albedo tiles match {alb_pattern}")

    out_path = com_config_dict['out_path']

    # set up the soil module shared data structure
    soil_data = SoilData()
    n_cells = out_grid_data.num_cells
    print(f"  Allocating SoilData for {n_cells} land cells")
    soil_data.allocate(n_cells=n_cells, n_levsoi=N_LEVSOI)

    logger.info("Processing soil module")
    for key in REQUIRED_SOURCES:
        src = sources[key]
        variables = ALBEDO_SRC_VARS if key == 'albedo' else src.get('variables', [src.get('variable', '')])
        logger.info(f"  {key} source: {Path(src.get('path', '')) / src.get('name', '')} (variables {variables})")
    logger.info(f"  decomp_box_size_degrees: {decomp_box_size_degrees}")

    # Determine the number of worker processes to use.
    # Priority: SRUN_CPUS_PER_TASK -> SLURM_CPUS_PER_TASK -> SLURM_CPUS_ON_NODE -> mp.cpu_count()
    omp_threads_int = (
        tools.parse_cpu_env('SRUN_CPUS_PER_TASK') or
        tools.parse_cpu_env('SLURM_CPUS_PER_TASK') or
        tools.parse_cpu_env('SLURM_CPUS_ON_NODE') or
        mp.cpu_count()
    )
    logger.info(f"soil: using {omp_threads_int} workers")

    decomp_indices = []
    decomp_ll_limits = []
    landgen_io.set_decomp_cell_idx_ll_limits(
        out_grid_data, decomp_indices, decomp_ll_limits,
        decomp_box_size_degrees, out_path)

    data_chunks = []
    for row_indices, ll in zip(decomp_indices, decomp_ll_limits):
        if len(row_indices) == 0:
            continue  # skip empty (ocean-only) chunks
        data_chunks.append((sources, com_config_dict, ll, row_indices))

    # Sort largest chunks first (most cells = slowest) so they are dispatched
    # immediately and don't create a long tail at the end of the job.
    data_chunks.sort(key=lambda t: len(t[-1]), reverse=True)  # row_indices is last

    updated_vars = list(LI_KEYS) + ['pct_grvl', 'soil_color', 'soil_order'] + erosion_vars + ALBEDO_OUT_VARS

    print(f"  Submitting {len(data_chunks)} soil chunks to pool of {omp_threads_int} workers")
    with mp.Pool(processes=omp_threads_int, initializer=tools.init_worker_grid, initargs=(out_grid_data,)) as pool:
        for chunk_soil_data in pool.imap_unordered(_soil_process_star, data_chunks):
            soil_data.copy_from(chunk_soil_data, updated_vars)
            del chunk_soil_data

    # static output: no time dimension
    landgen_io.write_module_netcdf(out_grid_data, soil_data, out_path, out_fname,
                                   year=None, timevars=None, varnames=updated_vars, ll_limits=None)

    # free the module-specific shared data structure
    soil_data = None
    return
