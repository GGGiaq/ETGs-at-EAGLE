import os
import csv
import shelve
import pandas as pd
from EAGLE_workflow_new import *

SnapNums = [28, 27]

base_folder = 'run'
os.makedirs(base_folder, exist_ok=True)

# Requires SQL-extracted CSV containing GroupID, SubGroupID, and MassStar columns.
df = pd.read_csv('mass_id_subid_snapnum.csv')
df = df[np.log10(df['MassStar']) > 10.3]

# Segment the DataFrame by snapshot number.
sub28 = df[df.SnapNum == 28]
sub27 = df[df.SnapNum == 27]

id_sub_28 = list(zip(sub28['GroupNumber'], sub28['SubGroupNumber']))
id_sub_27 = list(zip(sub27['GroupNumber'], sub27['SubGroupNumber']))

# Execute the workflow extraction and cache results.
with shelve.open(f"{base_folder}/EAGLE_catalog_nr") as db:
    for SnapNum in SnapNums[0]:
        if SnapNum == 28:
            ids = id_sub_28
        else:
            ids = id_sub_27

        print(f'# of galaxy found for snap:{SnapNum} is ', len(ids))
        for id in ids[0]:
            try:
                db[f"GAL_{id[0]}-{id[1]}-{SnapNum}"] = EAGLE_workflow(SnapNum, id[0], id[1])
            except:
                continue

with shelve.open(f"{base_folder}/EAGLE_catalog_nr") as db:
    data = dict(db)

# Collect all dictionary keys from cached records.
all_keys = []
seen = set()
for rows in data.values():
    if rows is None:
        continue
    for row in rows:
        if row is None:
            continue
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

# Write output catalog to a flat CSV file.
with open(f"{base_folder}/CATALOG_EAGLE_raw.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=all_keys)
    writer.writeheader()

    for rows in data.values():
        if rows is None:
            continue
        for row in rows:
            if row is None:
                continue
            writer.writerow(row)