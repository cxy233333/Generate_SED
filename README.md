# Galaxy SED Processing

This project provides a pipeline to compute **Spectral Energy Distributions (SEDs)** and synthetic photometry for galaxies based on their star particles. It uses **FSPS**, **sedpy**, and astrophysical data processing libraries to produce galaxy spectra and broadband magnitudes.

---

## Features

- Compute galaxy SEDs from star particle data.
- Generate broadband photometry using LSST filters.
- Save results in HDF5 format (including spectra, photometry, and metadata).
- Parallel processing with `ProcessPoolExecutor` for efficiency.
- Memory monitoring and detailed logging.

---

## Requirements

All dependencies are listed in **requirements.txt**. Install them with:

```bash
pip install -r requirements.txt
```

---

## Input

- **CSV file** containing star particle properties. Required columns:
  - `galaxy_id`: Unique ID for each galaxy
  - `star_age_Gyr`: Stellar age (Gyr)
  - `star_Metallicity`: Stellar metallicity (Z)
  - `star_InitialMass`: Initial stellar mass (solar masses)
  - `star_mass`: Current stellar mass (solar masses)

Example input file: `input_sfh_9-10.csv`

---

## Output

- **HDF5 file** containing:
  - Base wavelength grid
  - Filter transmission curves and metadata
  - For each galaxy:
    - Smoothed wavelength grid
    - Combined spectrum
    - Photometry (maggies)
    - Photometric noise estimate
    - Metadata (galaxy ID, number of stars, current mass)

Example output file: `galaxy_seds_9-10.h5`

---

## Usage

Run the main script:

```bash
python generate_SED.py
```

The script will:

1. Load the input CSV file.
2. Process each galaxy’s star particles in parallel.
3. Save SEDs and photometry to the HDF5 output file.

---

## Logging

Logs are saved both to console and `galaxy_sed_processing.log`.

---

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

