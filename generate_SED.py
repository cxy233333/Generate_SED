import os
import sys
import pandas as pd
import numpy as np
import fsps
from astropy.cosmology import FlatLambdaCDM
import sedpy
import h5py
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import psutil
import logging

# ---------------------------------------------------
# Logging setup
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("galaxy_sed_processing.log")
    ]
)
logger = logging.getLogger()

# ---------------------------------------------------
# Configuration
# ---------------------------------------------------
NUM_CPUS = 25 # Adjust according to your server cores
INPUT_FILE = os.path.join(os.path.expanduser("~"), "input_sfh_9-10.csv")
OUTPUT_FILE = os.path.join(os.path.expanduser("~"), "galaxy_seds_9-10.h5")
BATCH_SIZE = 10000 # Number of star particles per batch
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# ---------------------------------------------------
# Physical constants
# ---------------------------------------------------
COSMO = FlatLambdaCDM(H0=67.74, Om0=0.3089)
COSMIC_AGE = COSMO.age(0).value
DISTANCE_CM = 3.086e19 # 10 pc in cm
C_LIGHT = 2.99792e18
AB_ZERO_FNU = 3631e-23

# Pre-computed conversion factor
FLUX_CONVERSION = 3.828e33 / (4 * np.pi * (DISTANCE_CM**2)) / 3631 / 1e-23

# ---------------------------------------------------
# Filter setup
# ---------------------------------------------------
FILTER_NAMES = ['lsst_baseline_{0}'.format(b) for b in ['u', 'g', 'r', 'i', 'z', 'y']]
FILTERS = sedpy.observate.load_filters(FILTER_NAMES)
AB_ZERO_FLAMS = [AB_ZERO_FNU * C_LIGHT / f.wave_effective**2 for f in FILTERS]

FILTER_PROPERTIES = []
for fil in FILTERS:
    wave_trans = fil.wavelength
    trans = fil.transmission
    FILTER_PROPERTIES.append({
        'wave': wave_trans,
        'trans': trans,
        'denominator': np.trapz(trans, wave_trans)
    })

# ---------------------------------------------------
# Wavelength grid from FSPS
# ---------------------------------------------------
def get_base_wave():
    sp = fsps.StellarPopulation(zcontinuous=1)
    wave, _ = sp.get_spectrum(tage=1.0)
    return wave

BASE_WAVE = get_base_wave()

# ---------------------------------------------------
# FSPS initialization for workers
# ---------------------------------------------------
def init_worker():
    global worker_sp
    try:
        worker_sp = fsps.StellarPopulation(
            zcontinuous=1,
            sfh=0,
            add_neb_emission=False,
            imf_type=2,
        )
        _, _ = worker_sp.get_spectrum(tage=1.0)   # Warm-up call
        logger.info("Worker initialized successfully")
    except Exception as e:
        logger.error(f"FSPS initialization failed: {str(e)}")
        worker_sp = None

# ---------------------------------------------------
# SED calculation for single star particle
# ---------------------------------------------------
def calculate_star_sed(star_mass, star_metallicity, star_age_g):
    if star_age_g <= 0 or not np.isfinite(star_age_g):
        star_age_g = max(1e-6, min(star_age_g, COSMIC_AGE))
    
    if star_metallicity <= 0 or not np.isfinite(star_metallicity):
        star_metallicity = 1e-4
    
    try:
        worker_sp.params["logzsol"] = np.log10(max(1e-4, star_metallicity))
        _, spec = worker_sp.get_spectrum(tage=max(1e-3, min(star_age_g, COSMIC_AGE)))
        return spec * star_mass * FLUX_CONVERSION
    except Exception as e:
        logger.error(f"Error in star SED calculation: mass={star_mass}, Z={star_metallicity}, age={star_age_g}: {str(e)}")
        return np.zeros_like(BASE_WAVE)

# ---------------------------------------------------
# Batch SED calculation
# ---------------------------------------------------
def calculate_batch_sed(batch_data):
    masses, metallicities, ages = batch_data
    batch_spec = np.zeros_like(BASE_WAVE)
    
    for mass, z, age in zip(masses, metallicities, ages):
        spec = calculate_star_sed(mass, z, age)
        batch_spec += spec
    
    return batch_spec

# ---------------------------------------------------
# Photometry calculation
# ---------------------------------------------------
def calculate_photometry(spec):
    spec_erg = (spec * 3631 * 1e-23 * C_LIGHT / BASE_WAVE**2)
    phot_maggies = np.zeros(len(FILTERS))
    
    for i, fp in enumerate(FILTER_PROPERTIES):
        spec_interp = np.interp(
            fp['wave'], 
            BASE_WAVE, 
            spec_erg, 
            left=0, 
            right=0
        )
        numerator = np.trapz(spec_interp * fp['trans'], fp['wave'])
        flux_flam = numerator / fp['denominator']
        phot_maggies[i] = flux_flam / AB_ZERO_FLAMS[i]
    
    return phot_maggies

# ---------------------------------------------------
# Spectral smoothing by resolution
# ---------------------------------------------------
def smooth_by_resolution(wave, spec, R, mode='median_index'):
    N = len(wave)
    i = 0
    new_waves = []
    new_specs = []
    while i < N:
        lam0 = wave[i]
        delta_lambda_min = lam0 / R
        j = i + 1
        while j < N and (wave[j] - lam0) < delta_lambda_min:
            j += 1
        spec_mean = np.mean(spec[i:j])
        if mode == 'first':
            chosen_wave = wave[i]
        elif mode == 'median_index':
            mid_idx = i + (j - i - 1) // 2
            chosen_wave = wave[mid_idx]
        elif mode == 'mean':
            chosen_wave = np.mean(wave[i:j])
        else:
            raise ValueError("mode must be 'first', 'median_index' or 'mean'")
        new_waves.append(chosen_wave)
        new_specs.append(spec_mean)
        i = j
    return np.array(new_waves), np.array(new_specs)

# ---------------------------------------------------
# Memory monitor
# ---------------------------------------------------
def monitor_memory():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)  

# ---------------------------------------------------
# Per-galaxy processing
# ---------------------------------------------------
def process_galaxy_sed(galaxy_id, df):
    try:
        start_time = time.time()
        mem_start = monitor_memory()
        logger.info(f"Processing galaxy {galaxy_id}...")

        selected_data = df[df['galaxy_id'] == galaxy_id]
        if selected_data.empty:
            logger.warning(f"No data found for galaxy {galaxy_id}")
            return None

        valid_mask = (selected_data['star_age_Gyr'] > 0) & (selected_data['star_Metallicity'] > 0)
        if not valid_mask.any():
            logger.warning(f"No valid stars for galaxy {galaxy_id}")
            return None
        
        selected_data = selected_data[valid_mask]
        n_stars = len(selected_data)
        logger.info(f"Galaxy {galaxy_id} has {n_stars} valid stars")
    
        current_mass = selected_data['star_mass'].sum()

        ages_arr = selected_data['star_age_Gyr'].values
        zs_arr = selected_data['star_Metallicity']
        masses_arr = selected_data['star_InitialMass'].values

        spec_combined = np.zeros_like(BASE_WAVE)
       
        n_batches = (n_stars + BATCH_SIZE - 1) // BATCH_SIZE
        for batch_idx in range(n_batches):
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min((batch_idx + 1) * BATCH_SIZE, n_stars)
     
            batch_masses = masses_arr[start_idx:end_idx]
            batch_zs = zs_arr[start_idx:end_idx]
            batch_ages = ages_arr[start_idx:end_idx]

            batch_spec = calculate_batch_sed((batch_masses, batch_zs, batch_ages))
            spec_combined += batch_spec

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == n_batches:
                mem_usage = monitor_memory()
                logger.info(f"Galaxy {galaxy_id}: Batch {batch_idx+1}/{n_batches} processed. Memory: {mem_usage:.2f} GB")

        phot_maggies = calculate_photometry(spec_combined)
        phot_noise = phot_maggies / 30  # SNR=30
        
        new_wave, new_spec = smooth_by_resolution(BASE_WAVE, spec_combined, R=2000, mode='mean')

        proc_time = time.time() - start_time
        mem_end = monitor_memory()
        logger.info(f"Completed galaxy {galaxy_id} in {proc_time:.2f} seconds. Memory delta: {mem_end - mem_start:.2f} GB")
        
        return galaxy_id, new_wave, new_spec, phot_maggies, phot_noise, current_mass
    
    except Exception as e:
        logger.error(f"Error processing galaxy {galaxy_id}: {str(e)}", exc_info=True)
        return None

# ---------------------------------------------------
# Main routine
# ---------------------------------------------------
def main():
    start_time = time.time()
    logger.info(f"Starting galaxy SED processing")
    logger.info(f"Environment check:")
    logger.info(f"  Python: {sys.version}")
    logger.info(f"  NumPy: {np.__version__}")
    logger.info(f"  FSPS: {fsps.__version__}")
    logger.info(f"  Input file: {INPUT_FILE}")
    logger.info(f"  Output file: {OUTPUT_FILE}")
    logger.info(f"  CPUs: {NUM_CPUS}, Batch size: {BATCH_SIZE}")

    logger.info(f"Loading data from {INPUT_FILE}...")
    try:
        cols = ['galaxy_id', 'star_age_Gyr', 'star_Metallicity', 'star_InitialMass', 'star_mass']
        df_full = pd.read_csv(INPUT_FILE, usecols=cols)

        valid_mask = (df_full['star_age_Gyr'] > 0) & (df_full['star_Metallicity'] > 0)
        df_full = df_full[valid_mask]
        
        galaxy_ids = sorted(df_full['galaxy_id'].unique())
        logger.info(f"Loaded {len(df_full)} star particles for {len(galaxy_ids)} galaxies")
    except Exception as e:
        logger.error(f"Error loading input data: {str(e)}", exc_info=True)
        return

    logger.info(f"Creating HDF5 file: {OUTPUT_FILE}")
    try:
        with h5py.File(OUTPUT_FILE, 'w') as hdf:
            hdf.create_dataset("base_wavelength", data=BASE_WAVE, compression="gzip")

            filter_grp = hdf.create_group("filters")
            for i, f in enumerate(FILTERS):
                f_grp = filter_grp.create_group(f"filter_{i}")
                f_grp.attrs["name"] = FILTER_NAMES[i]
                f_grp.create_dataset("wavelength", data=f.wavelength, compression="gzip")
                f_grp.create_dataset("transmission", data=f.transmission, compression="gzip")
                f_grp.attrs["ab_zero_flam"] = AB_ZERO_FLAMS[i]

            hdf.attrs["cosmic_age"] = COSMIC_AGE
            hdf.attrs["distance_cm"] = DISTANCE_CM
            hdf.attrs["c_light"] = C_LIGHT
            hdf.attrs["ab_zero_fnu"] = AB_ZERO_FNU
            hdf.attrs["flux_conversion"] = FLUX_CONVERSION
    except Exception as e:
        logger.error(f"Error creating HDF5 file: {str(e)}", exc_info=True)
        return

    logger.info(f"Processing {len(galaxy_ids)} galaxies using {NUM_CPUS} CPUs...")
    processed_count = 0
    failed_count = 0
    
    with ProcessPoolExecutor(max_workers=NUM_CPUS, initializer=init_worker) as executor:
        futures = {executor.submit(process_galaxy_sed, gid, df_full): gid for gid in galaxy_ids}

        with tqdm(total=len(futures), desc="Processing galaxies") as pbar:
            for future in as_completed(futures):
                galaxy_id = futures[future]
                try:
                    result = future.result()
                    if result is not None:
                        gid, wave, spec, phot, noise, current_mass = result

                        with h5py.File(OUTPUT_FILE, 'a') as hdf:
                            grp = hdf.create_group(f"galaxy_{gid}")
                            grp.create_dataset("wavelength", data=wave, compression="gzip")
                            grp.create_dataset("spectrum", data=spec, compression="gzip")
                            grp.create_dataset("phot_maggies", data=phot)
                            grp.create_dataset("phot_noise", data=noise)
                            grp.attrs["galaxy_id"] = gid
                            grp.attrs["n_stars"] = len(df_full[df_full['galaxy_id'] == gid])
                            grp.attrs["current_mass"] = current_mass
                        
                        processed_count += 1
                        logger.info(f"Saved galaxy {gid} to HDF5")
                    else:
                        failed_count += 1
                        logger.warning(f"Failed to process galaxy {galaxy_id}")
                except Exception as e:
                    failed_count += 1
                    logger.error(f"Error processing galaxy {galaxy_id}: {str(e)}", exc_info=True)
                
                pbar.update(1)

    end_time = time.time()
    total_time = end_time - start_time
    logger.info(f"Processing completed in {total_time:.2f} seconds")
    logger.info(f"Successfully processed {processed_count} galaxies")
    logger.info(f"Failed to process {failed_count} galaxies")
    logger.info(f"SED data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()