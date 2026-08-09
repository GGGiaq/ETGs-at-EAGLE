# ETGs@EAGLE

Repository for the extraction of structural and kinematical data of Early Type Galaxies (ETGs) from the EAGLE reference volume simulation (`Ref-L100N1504`). The objective of this analysis is assessing the effect of dynamical corrections on aperture velocity dispersion, as well as evaluating the impact of observational realism on the Fundamental Plane of ETGs.

---

## Repository Architecture & Pipeline Flow

The codebase is organized as a sequential data reduction and analysis pipeline:

```mermaid
graph TD
    A[Database Query & Snapshot Reading] --> B[Stellar Population Synthesis]
    B --> C[Photometric Sérsic Profiling]
    C --> D[Density Slopes & Kinematic Corrections]
    D --> E[Data Trimming & Cleaning]
    E --> F[Fundamental Plane Fitting & Plotting]
```

### 1. Data Query & Particle Extraction
* [`EAGLE_reader.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_reader.py): Queries the EAGLE database via `eagleSqlTools` to fetch subhalo properties and retrieves local HDF5 particle datasets. Handles periodic boundary wrapping and half-mass radius estimation.
* [`read_dataset.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/read_dataset.py): Streams specific particle fields (coordinates, velocities, masses, age, metallicity) from snapshot files in memory-efficient chunks.

### 2. Stellar Population Synthesis (SPS)
* [`EAGLE_SPS.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_SPS.py): Loads pre-computed FSPS lookup tables (`mag_grid`, `mass_grid`) and interpolates particle age and metallicity to estimate masses, r-band luminosities, and mass-to-light ratios (MLR).

### 3. Isophotal Profile & Sérsic Fitting
* [`EAGLE_photometry.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_photometry.py): Implements iterative luminosity centroiding, circularized effective radii calculation, logarithmic radial binning, and Sérsic surface brightness profile optimization via Least-Squares (`scipy.optimize.least_squares`).
* [`EAGLE_photometry_de.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_photometry_de.py): Alternative global optimizer using Differential Evolution (`scipy.optimize.differential_evolution`) to fit Sérsic profiles.

### 4. Kinematics & Velocity Dispersion Corrections
* [`EAGLE_los_veldisp.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_los_veldisp.py): Projects particle velocities to three orthogonal line-of-sight (LOS) axes and computes velocity dispersions within the effective radius.
* [`EAGLE_veldisp_corrected.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_veldisp_corrected.py): Applies empirical and analytical aperture corrections incorporating luminosity weighting to model realistic fiber velocity dispersions.

### 5. Density Profile Slopes
* [`EAGLE_get_slopes.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_get_slopes.py): Fits spherical shell density profiles for stellar, gas, dark matter, and total components using log-log linear regressions.

### 6. Workflow Orchestrators
* [`EAGLE_workflow_new.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_workflow_new.py): The main driver script executing SPS, photometry, slopes, and kinematic calculations on a single subhalo.
* [`EAGLE_workflow.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_workflow.py) / [`EAGLE_workflow_extras.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_workflow_extras.py) / [`EAGLE_workflow_for_csv.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_workflow_for_csv.py): Variant workflows configured for specialized outputs and CSV formatting.
* [`EAGLE_catalog_make_pit.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_catalog_make_pit.py): Main sequential catalog assembly script using `shelve` to store intermediate data.
* [`parallel_test.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/parallel_test.py): Multiprocessing wrapper executing the workflow in parallel across multiple CPU cores with a thread-safe CSV streaming lock.

### 7. Data Cleaning, Trimming & Fitting
* [`EAGLE_trimmer.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_trimmer.py): Merges raw catalogues, filters ETG candidates (Sérsic index $n \ge 2$, sSFR threshold), and applies Mahalanobis distance outlier detection using Minimum Covariance Determinant (`MinCovDet`).
* [`fp_plane_fit.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/fp_plane_fit.py): Fits the Fundamental Plane ($\log R_e = a \log \sigma + b \log \langle I_e \rangle + c$) using direct least-squares or orthogonal PCA fitting. Employs bootstrap resampling for parameter error estimation and out-of-bag validation.
* [`EAGLE_make_plots.py`](file:///c:/Code/ETGs-at-EAGLE%20-%20Copia/EAGLE_make_plots.py): Generates scaling relations and density slope comparison plots contrasting EAGLE results with TNG models.

---

## Dependencies

* `Python 3.x`
* `numpy`
* `scipy`
* `pandas`
* `matplotlib`
* `astropy`
* `scikit-learn`
* `h5py`
* `eagleSqlTools`

---

## Acknowledgements

I must deeply thank [Dr. P. Ferreira](https://github.com/pi-ferreira) for having contributed in large part to the structure of this pipeline and for his support throughout.
