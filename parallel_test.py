import os
import csv
from multiprocessing import Pool, cpu_count, Manager
import numpy as np
import pandas as pd
from EAGLE_workflow_new import EAGLE_workflow

SnapNums = [28, 27]
base_folder = 'new_run_test'
os.makedirs(base_folder, exist_ok=True)

# Select subhalos above the stellar mass threshold.
df = pd.read_csv('mass_id_subid_snapnum.csv')
df = df[np.log10(df['MassStar']) > 10.3]

sub28 = df[df.SnapNum == 28]
sub27 = df[df.SnapNum == 27]

id_sub_28 = list(zip(sub28['GroupNumber'], sub28['SubGroupNumber']))
id_sub_27 = list(zip(sub27['GroupNumber'], sub27['SubGroupNumber']))

out_csv = os.path.join(base_folder, "new_run_catalog.csv")

# Initialize output CSV file.
if not os.path.exists(out_csv):
    with open(out_csv, "w", newline="") as f:
        pass


def process_id(args):
    SnapNum, gal_id, gal_subid, lock = args
    try:
        rows = EAGLE_workflow(SnapNum, gal_id, gal_subid)

        if rows is None:
            return f"Empty {gal_id}-{gal_subid} Snap {SnapNum}"

        for row in rows:
            if row is None:
                continue

            # Thread-safe write to CSV file.
            with lock:
                file_exists = os.path.getsize(out_csv) > 0
                with open(out_csv, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row.keys())

                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(row)

        return f"Done {gal_id}-{gal_subid} Snap {SnapNum}"

    except Exception as e:
        return f"Error {gal_id}-{gal_subid} Snap {SnapNum}: {e}"


if __name__ == "__main__":
    tasks = []
    manager = Manager()
    lock = manager.Lock()

    # Build parameter list for multiprocessing.
    for SnapNum in SnapNums:
        ids = id_sub_28 if SnapNum == 28 else id_sub_27
        print(f'# of galaxies found for snap:{SnapNum} is {len(ids)}')
        for id in ids:
            gal_id, gal_subid = id[0], id[1]
            tasks.append((SnapNum, gal_id, gal_subid, lock))

    # Run parallel pipeline.
    ncores = min(16, cpu_count())
    with Pool(processes=ncores) as pool:
        for status in pool.imap_unordered(process_id, tasks):
            print(status)

    print(f"Results streamed to {out_csv}")
