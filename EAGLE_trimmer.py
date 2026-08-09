import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import MinCovDet

warnings.filterwarnings("ignore")

raw_cat_path = 'latest_raw_catalog.csv'

if raw_cat_path == 'path/to/catalog/':
    print('The path must be changed!')

df = pd.read_csv(raw_cat_path)

out_folder = './clean_csvs'
if not os.path.exists(out_folder):
    os.mkdir(out_folder)

# Merge stellar masses database to the main DataFrame.
massess = pd.read_csv('total_stellar_masses.csv')

snap_to_z = {
    28: 0,
    27: 0.1
}
massess['Redshift'] = massess['SnapNum'].map(snap_to_z)

df = df.merge(
    massess[['TotMassStar', 'GroupNumber', 'SubGroupNumber', 'Redshift']],
    left_on=['EAGLE_ID', 'SUBGROUPNUM', 'REDSHIFT'],
    right_on=['GroupNumber', 'SubGroupNumber', 'Redshift'],
    how='left'
)
df = df.drop(columns=['GroupNumber', 'SubGroupNumber', 'Redshift'])

# Filter DataFrame by fitting method (default is DE).
fm = 'DE'
df = df[df.FITTING_METHOD == fm]

ETGs = df[df.isETG]

# Calculate log10 values for the physical parameters.
to_log = [
    'HALFLIGHT_RAD', 'SERSIC_LUM', 'LUM_HALFLIGHT_RAD', 'LUM_TWO_HALFLIGHT_RAD',
    'HALFLIGHT_BRIGHTNESS', 'HALFLIGHT_BRIGHTNESS_DIR', 'HALFLIGHT_RAD_DIR',
    'SERSIC_MASS_STAR', 'MASS_STAR_HALFLIGHT_RAD', 'MASS_STAR_TWO_HALFLIGHT_RAD',
    'MASS_GAS', 'MASS_DM', 'MASS_ALL', 'MASS_ALL_HMR', 'HMRAD_STAR',
    'MASS_DM_HMR', 'MASS_GAS_HMR', 'MASS_STAR_HMR', 'SPS_LUM', 'MASS_STAR_EAGLE',
    'MASS_STAR_FSPS', 'SPS_LUM_HALFLIGHT_RAD', 'SPS_LUM_TWO_HALFLIGHT_RAD',
    'SPS_MASS_STAR_HALFLIGHT_RAD', 'SPS_MASS_STAR_TWO_HALFLGHT_RAD',
    'EAGLE_MASS_STAR_HALFLIGHT_RAD', 'EAGLE_MASS_STAR_TWO_HALFLIGHT_RAD',
    'SIGMA_CORR', 'SIGMA_EFF'
]
ETGs[to_log] = np.log10(ETGs[to_log])

tot_obs_gals = sum(df.isETG)

# Perform Mahalanobis distance outlier detection.
ETGs_features = ETGs[[
    'SERSIC_IDX', 'HALFLIGHT_RAD', 'HALFLIGHT_BRIGHTNESS',
    'AXIS_RATIO', 'SLOPE_STAR', 'SLOPE_DM', 'SLOPE_ALL'
]]

old_bounds = ETGs_features.describe().loc[['max', 'min']]

mcd = MinCovDet().fit(ETGs_features)
ETGs['SQ_MAHAL'] = mcd.mahalanobis(ETGs_features)
threshold = chi2.ppf((1 - 0.01), ETGs_features.shape[1])
outliers = ETGs[ETGs['SQ_MAHAL'] >= threshold]
ETGs = ETGs[ETGs['SQ_MAHAL'] < threshold]

new_bounds = ETGs[[
    'SERSIC_IDX', 'HALFLIGHT_RAD', 'HALFLIGHT_BRIGHTNESS',
    'AXIS_RATIO', 'SLOPE_STAR', 'SLOPE_DM', 'SLOPE_ALL'
]].describe().loc[['max', 'min']]

clean_obs_gals = sum(ETGs.isETG)

# Log results of cleaning bounds.
with open(f'{out_folder}/cleanup_log.txt', 'a') as f:
    f.writelines([
        f'The total number of observed galaxies is {tot_obs_gals} \n',
        f'The number of clean galaxies is {clean_obs_gals} \n \n',
        f'Old bounds: {old_bounds} \n\n',
        f'New bounds: {new_bounds}'
    ])

# Handle empty mask representations.
ETGs.AV_SLOPE_GAS[ETGs.AV_SLOPE_GAS == '(0, 0, 0, 0, 0)'] = np.nan
ETGs['AV_SLOPE_GAS'] = pd.to_numeric(ETGs['AV_SLOPE_GAS'], errors='coerce')

outliers.AV_SLOPE_GAS[outliers.AV_SLOPE_GAS == '(0, 0, 0, 0, 0)'] = np.nan
outliers['AV_SLOPE_GAS'] = pd.to_numeric(outliers['AV_SLOPE_GAS'], errors='coerce')

# Align output DataFrame columns with standard model schema.
df_cret = pd.read_csv('EAGLE_model_columns.csv')
cols = list(df_cret.columns)
cols.insert(2, 'SUBGROUPNUM')

ETGs['MLR'] = ETGs['MLR_EAGLE']
ETGs['EAGLE_MASS_STAR_30KPC'] = ETGs['MASS_STAR_EAGLE']
ETGs['EAGLE_MASS_STAR'] = ETGs['TotMassStar']
df_cret = ETGs[cols]

ETGs = ETGs.drop(
    columns=['SQ_MAHAL', 'MLR', 'EAGLE_MASS_STAR_30KPC', 'EAGLE_MASS_STAR', 'isETG', 'isLTG']
)
outliers = outliers.drop(columns=['SQ_MAHAL', 'isETG', 'isLTG'])

df_cret.to_csv(f'{out_folder}/cret_csv.csv', index=False)
ETGs.to_csv(f'{out_folder}/clean_csv.csv', index=False)
outliers.to_csv(f'{out_folder}/outliers_csv.csv', index=False)