# management.py
# this module processes harvest and grazing data for the landgen workflow

# run() function is the main entry point for this module, and will be called by process_single_year in land_type.py

import multiprocessing as mp
import logging
from pathlib import Path
from .shared_data import LtData
from . import landgen_io
from . import tools
# import normalize_cell # not created yet
import numpy as np
import os
import traceback
import time
import shutil
import tempfile

logger = logging.getLogger('landgen')

def _management_process_star(args):
    """Module-level wrapper so imap_unordered can unpack the args tuple."""
    return management_process(*args)

########## define some module-specific constants here

# Default harvest variable names from the LUH3 transitions file
LUH3_HARVEST_FRAC_VARS = [
    'primf_harv',   # wood harvest area from primary forest land
    'primn_harv',   # wood harvest area from primary non forest land
    'secmf_harv',   # wood harvest area from secondary mature forest land
    'secyf_harv',   # wood harvest area from secondary young forest land
    'secnf_harv',   # wood harvest area from secondary non forest land
]

LUH3_HARVEST_MASS_VARS = [
    'primf_bioh',   # wood harvest biomass carbon from primary forest land
    'primn_bioh',   # wood harvest biomass carbon from primary non forest land
    'secmf_bioh',   # wood harvest biomass carbon from secondary mature forest land
    'secyf_bioh',   # wood harvest biomass carbon from secondary young forest land
    'secnf_bioh',   # wood harvest biomass carbon from secondary non forest land
]

LUH3_HARVEST_VARS = LUH3_HARVEST_FRAC_VARS + LUH3_HARVEST_MASS_VARS

########## define helper functions for management run() here

##### management_process()

## arguments
# lc_data: land cover data structure that is passed between modules
# year: the year for which to process the land cover data
# source_data_path: base path to the source data
# landgen_grid_path: path from source_data_path and the filename of the landgen grid
# out_path: base path for the output data; this is needed to read in the previous year's management data

## output

def management_process(year, harvest_path, harvest_name, grazing_path, grazing_names,
                      com_config_dict, ll_limits, row_indices):
    """Compute regridded harvest/grazing for one spatial chunk.
    Each worker reads its own source data (simple starmap approach like landcover.py).
    Returns chunk LtData object with cell_idx, harvest_frac, harvest_mass, and grazing_frac populated.
    """
    t0 = time.time()
    try:
        return _management_process_impl(
            year, harvest_path, harvest_name, grazing_path, grazing_names,
            com_config_dict, ll_limits, row_indices
        )
    except Exception:
        print(f"ERROR in management_process chunk {ll_limits} year {year}:\n{traceback.format_exc()}", flush=True)
        raise
    finally:
        elapsed = time.time() - t0
        print(f"  chunk {ll_limits} year {year}: {elapsed:.1f}s", flush=True)

def _management_process_impl(year, harvest_path, harvest_name, grazing_path, grazing_names,
                             com_config_dict, ll_limits, row_indices):
    """Worker implementation: reads source data, regrids using modular workflow, returns chunk LtData.
    Each worker does its own I/O (simple starmap approach like landcover.py).
    Uses same workflow as landcover.py: write mesh once, then regrid each variable.
    """
    # grid is set once per worker by the pool initializer (tools.init_worker_grid)
    out_grid_data = tools.worker_grid()

    # each worker writes its temp files to a unique subdirectory to avoid collisions
    # NOTE: $SCRATCH is Lustre and can cause I/O stalls with many parallel workers;
    #   use /tmp (RAM-backed tmpfs on Perlmutter) to test its size limit.
    scratch_base = os.environ.get('SCRATCH') or os.environ.get('TMPDIR') or tempfile.gettempdir()
    tmp_dir = Path(tempfile.mkdtemp(dir=scratch_base, prefix=f'management_{year}_'))

    # Change CWD to the worker-local tmp_dir so that uraster's internally-generated
    # files (intermediate data files, logs) land here rather than in the shared job CWD,
    # preventing collisions between parallel workers.
    os.chdir(tmp_dir)

    # Redirect uraster's auto-created log files (utility.log, uraster.log, etc.)
    # into the per-worker tmp_dir so each process writes its own copy and there
    # are no cross-worker conflicts on shared filesystems.
    tools.redirect_uraster_logs(tmp_dir)

    # Read source data (each worker reads its own copy)
    source_data_path = Path(com_config_dict['source_data_path'])
    harvest_data = landgen_io.read_netcdf_ll(year, source_data_path / harvest_path / harvest_name, LUH3_HARVEST_VARS, ll_limits)
    grazing_data = {}
    for stem, grazing_name in grazing_names.items():
        grazing_data[stem] = landgen_io.read_netcdf_ll(year, source_data_path / grazing_path / grazing_name, [stem], ll_limits)

    # Create chunk-sized LtData object
    n_chunk_cells = len(row_indices)
    n_harvest_frac = len(LUH3_HARVEST_FRAC_VARS)
    n_harvest_mass = len(LUH3_HARVEST_MASS_VARS)
    n_grazing = len(grazing_names)

    chunk_lt_data = LtData()
    chunk_lt_data.cell_idx     = np.array(row_indices, dtype=np.int64)
    chunk_lt_data.harvest_frac = np.zeros((n_chunk_cells, n_harvest_frac), dtype=np.float64)
    chunk_lt_data.harvest_mass = np.zeros((n_chunk_cells, n_harvest_mass), dtype=np.float64)
    chunk_lt_data.grazing_frac = np.zeros((n_chunk_cells, n_grazing), dtype=np.float64)

    try:
        # Write mesh once per chunk (same approach as landcover.py)
        #mesh_file = tmp_dir / 'mesh.geojson'
        #landgen_io.write_mesh_to_geojson(out_grid_data, mesh_file, row_indices)
        #mesh_file = tmp_dir / 'mesh.gpkg'
        #landgen_io.write_mesh_to_geopackage(out_grid_data, mesh_file, row_indices)
        mesh_file = tmp_dir / 'mesh.fgb'
        landgen_io.write_mesh_to_flatgeobuf(out_grid_data, mesh_file, row_indices)

        # LUH3 (0.25°) is coarser than the mesh and uraster only keeps pixels whose centre lies
        # inside a cell, so split each pixel into k x k sub-pixels (~1/4 of the cell size),
        # one field at a time to limit memory. NaN (ocean) pixels are set to 0, giving a
        # fraction of the whole cell.
        cell_area_chunk = out_grid_data.cell_area[list(row_indices)]
        k = landgen_io.replication_factor(harvest_data['lon'], cell_area_chunk)

        # --- regrid harvest fraction variables ---
        # LUH3_HARVEST_FRAC_VARS order matches the n_harvest_frac=5 dimension in LtData:
        #   index 0: primf_harv, 1: primn_harv, 2: secmf_harv, 3: secyf_harv, 4: secnf_harv
        for i, varname in enumerate(LUH3_HARVEST_FRAC_VARS):
            # Write source data to GeoTIFF
            src_tif = tmp_dir / f"{varname}.tif"
            harvest_fine, harvest_lat, harvest_lon = landgen_io.replicate_latlon_pixels(
                np.nan_to_num(harvest_data[varname], nan=0.0), harvest_data['lat'], harvest_data['lon'], k)
            landgen_io.write_latlon_to_geotiff(
                harvest_fine,
                harvest_lat,
                harvest_lon,
                ll_limits,
                src_tif
            )
            del harvest_fine
            # Regrid using modular function
            print(f"  [PID {os.getpid()}] regrid_to_mesh START: harvest var={varname} ll_limits={ll_limits}", flush=True)
            regridded = landgen_io.regrid_to_mesh(
                mesh_file, {varname: src_tif},
                row_indices, out_grid_data,
                out_type='data'
            )
            print(f"  [PID {os.getpid()}] regrid_to_mesh DONE:  harvest var={varname} ll_limits={ll_limits}", flush=True)
            # cells with no valid source pixels come back from uraster as NaN; set to 0
            chunk_lt_data.harvest_frac[:, i] = np.nan_to_num(regridded, nan=0.0)

        # --- regrid harvest biomass variables ---
        # LUH3_HARVEST_MASS_VARS order matches the n_harvest_mass=5 dimension in LtData:
        # 5: primf_bioh, 6: primn_bioh, 7: secmf_bioh, 8: secyf_bioh, 9: secnf_bioh
        #  Note that the biomass carbon variables (primf_bioh, etc) are not currently used in mksurfdat, but we regrid them here for completeness and potential future use.
        for i, varname in enumerate(LUH3_HARVEST_MASS_VARS):
            # Write source data to GeoTIFF
            src_tif = tmp_dir / f"{varname}.tif"
            harvest_fine, harvest_lat, harvest_lon = landgen_io.replicate_latlon_pixels(
                np.nan_to_num(harvest_data[varname], nan=0.0), harvest_data['lat'], harvest_data['lon'], k)
            landgen_io.write_latlon_to_geotiff(
                harvest_fine,
                harvest_lat,
                harvest_lon,
                ll_limits,
                src_tif
            )
            del harvest_fine
            # Regrid using modular function
            print(f"  [PID {os.getpid()}] regrid_to_mesh START: harvest var={varname} ll_limits={ll_limits}", flush=True)
            regridded = landgen_io.regrid_to_mesh(
                mesh_file, {varname: src_tif},
                row_indices, out_grid_data,
                out_type='data'
            )
            print(f"  [PID {os.getpid()}] regrid_to_mesh DONE:  harvest var={varname} ll_limits={ll_limits}", flush=True)
            chunk_lt_data.harvest_mass[:, i] = np.nan_to_num(regridded, nan=0.0)

        # --- regrid grazing variables ---
        # HYDE3.5 data is km² per source pixel and uraster returns a mean (not a sum),
        # so convert to a fraction of pixel area before regridding.
        # NaN (ocean) pixels are set to 0, giving a fraction of the whole cell.
        # Split pixels into k x k sub-pixels when HYDE (5') is not much finer than the mesh.

        # Use stems as keys (e.g., 'pasture' not 'pasture.nc') to match grazing_data dict
        grazing_stems = [Path(name).stem for name in grazing_names.keys()]
        for i, stem in enumerate(grazing_stems):
            pixel_area_km2 = landgen_io.latlon_cell_area_km2(grazing_data[stem]['lat'],
                                                             grazing_data[stem]['lon'])
            grazing_pixel_frac = np.nan_to_num(grazing_data[stem][stem] / pixel_area_km2[:, None], nan=0.0)
            k = landgen_io.replication_factor(grazing_data[stem]['lon'], cell_area_chunk)
            grazing_fine, grazing_lat, grazing_lon = landgen_io.replicate_latlon_pixels(
                grazing_pixel_frac, grazing_data[stem]['lat'], grazing_data[stem]['lon'], k)
            # Write source data to GeoTIFF
            src_tif = tmp_dir / f"{stem}.tif"
            landgen_io.write_latlon_to_geotiff(
                grazing_fine,
                grazing_lat,
                grazing_lon,
                ll_limits,
                src_tif
            )
            del grazing_fine
            # Regrid using modular function
            print(f"  [PID {os.getpid()}] regrid_to_mesh START: grazing var={stem} ll_limits={ll_limits}", flush=True)
            regridded = landgen_io.regrid_to_mesh(
                mesh_file, {stem: src_tif},
                row_indices, out_grid_data,
                out_type='data'
            )
            print(f"  [PID {os.getpid()}] regrid_to_mesh DONE:  grazing var={stem} ll_limits={ll_limits}", flush=True)
            regridded = np.nan_to_num(regridded, nan=0.0)
            np.clip(regridded, 0.0, 1.0, out=regridded)    # clamp rounding artefacts (HYDE km² exceed pixel area by up to ~1e-4)
            chunk_lt_data.grazing_frac[:, i] = regridded

        return chunk_lt_data

    finally:
        # Clean up temp files
        shutil.rmtree(tmp_dir, ignore_errors=True)


########## run()

## called by land_type.process_single_year() for each year, and this is where the multiprocessing happens for the landcover module
## this sets up the pool and calls the management_process() function for each chunk of data

def run(lt_year_data, year, prev_year, harvest_path, harvest_name, grazing_path, grazing_names,
        com_config_dict, out_grid_data, decomp_box_size_degrees=10):

    print(f"Processing management module with parameters:")
    # todo: print the parameters here

    # Determine the number of worker processes to use.
    # Priority: SRUN_CPUS_PER_TASK -> SLURM_CPUS_PER_TASK -> SLURM_CPUS_ON_NODE -> mp.cpu_count()
    in_slurm = os.environ.get('SLURM_JOB_ID') is not None

    omp_threads_int = (
        tools.parse_cpu_env('SRUN_CPUS_PER_TASK') or
        tools.parse_cpu_env('SLURM_CPUS_PER_TASK') or
        tools.parse_cpu_env('SLURM_CPUS_ON_NODE') or
        mp.cpu_count()
    )

    if in_slurm:
        logger.info(f"Running under SLURM (job {os.environ['SLURM_JOB_ID']}): using {omp_threads_int} workers "
                    f"(SRUN_CPUS_PER_TASK={os.environ.get('SRUN_CPUS_PER_TASK')}, "
                    f"SLURM_CPUS_PER_TASK={os.environ.get('SLURM_CPUS_PER_TASK')}, "
                    f"SLURM_CPUS_ON_NODE={os.environ.get('SLURM_CPUS_ON_NODE')})")
    else:
        logger.info(f"Running locally: using {omp_threads_int} workers (mp.cpu_count())")

    # compute local decomp for this submodule using its configured chunk size
    decomp_indices = []
    decomp_ll_limits = []
    landgen_io.set_decomp_cell_idx_ll_limits(
        out_grid_data, decomp_indices, decomp_ll_limits,
        decomp_box_size_degrees, com_config_dict['out_path'])

    # Build data_chunks from the pre-computed decomp_indices / decomp_ll_limits
    # passed in from landgen.py via land_type.py.  These were produced by
    # set_decomp_cell_idx_ll_limits(), which computes tight vertex bounding boxes
    # per chunk — exactly the ll_limits that write_latlon_to_geotiff needs so the
    # raster slice fully covers every polygon in the chunk.
    #
    # decomp_indices contains 0-based row indices into out_grid_data arrays.
    # write_mesh_to_geopackage writes each cell's row index as the GeoPackage cellid property,
    # so regrid_to_mesh can look up uraster results directly by index.
    data_chunks = []
    for row_indices, ll in zip(decomp_indices, decomp_ll_limits):
        if len(row_indices) == 0:
            continue  # skip empty (ocean-only) chunks
        # Each tuple contains all args for management_process (starmap approach)
        data_chunks.append((
            year, harvest_path, harvest_name, grazing_path, grazing_names,
            com_config_dict, ll, row_indices
        ))

    # Sort largest chunks first (most cells = slowest) so they are dispatched
    # immediately and don't create a long tail at the end of the job.
    data_chunks.sort(key=lambda t: len(t[-1]), reverse=True)  # row_indices is last

    n_chunks = len(data_chunks)
    print(f"  Submitting {n_chunks} management chunks to pool of {omp_threads_int} workers")

    updated_vars = ['harvest_frac', 'harvest_mass', 'grazing_frac']
    with mp.Pool(processes=omp_threads_int, initializer=tools.init_worker_grid, initargs=(out_grid_data,)) as pool:
        for chunk_lt_data in pool.imap_unordered(_management_process_star, data_chunks):
            lt_year_data.copy_from(chunk_lt_data, updated_vars)
            del chunk_lt_data

    return
