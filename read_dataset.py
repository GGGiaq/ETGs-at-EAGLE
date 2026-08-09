"""Module to extract particle data from the EAGLE simulation dataset."""

import os
import glob
import re
import numpy as np
import h5py


def read_header(SnapNum):
    """Read cosmological parameters from snapshot header."""
    snap_dir = f'extracted_snaps\\snapshot_0{SnapNum}\\RefL0100N1504'

    def numeric_sort_key(path):
        m = re.search(r'\.(\d+)\.hdf5$', path)
        return int(m.group(1)) if m else -1

    files = sorted(glob.glob(f"{snap_dir}/**/*.hdf5", recursive=True),
                   key=numeric_sort_key)

    # Read cosmological scale parameters from the first snapshot file.
    f = h5py.File(files[0], 'r')
    a = f['Header'].attrs.get('Time')
    h = f['Header'].attrs.get('HubbleParam')
    boxsize = f['Header'].attrs.get('BoxSize')
    f.close()

    return {'a': a, 'h': h, 'boxsize': boxsize}


def read_galaxy(itype, att, GroupID, SnapNum, SubGroupID=0, chunksize=10**6):
    """Read specific particle attributes for a given subhalo."""
    snap_dir = f'extracted_snaps\\snapshot_0{SnapNum}\\RefL0100N1504'
    results = []

    def numeric_sort_key(path):
        m = re.search(r'\.(\d+)\.hdf5$', path)
        return int(m.group(1)) if m else -1

    files = sorted(glob.glob(f"{snap_dir}/**/*.hdf5", recursive=True),
                   key=numeric_sort_key)

    # Handle dark matter mass reading separately.
    if itype == 1 and att == 'Mass':
        n_particles = 0
        for fn in files:
            with h5py.File(fn, 'r') as f:
                group = f[f'PartType{itype}']
                dset_groups = group['GroupNumber']
                dset_subgroups = group['SubGroupNumber']

                dm_mass = f['Header'].attrs.get('MassTable')[1]
                cgs = f['PartType0/Mass'].attrs.get('CGSConversionFactor')
                aexp = f['PartType0/Mass'].attrs.get('aexp-scale-exponent')
                hexp = f['PartType0/Mass'].attrs.get('h-scale-exponent')

                a = f['Header'].attrs.get('Time')
                h = f['Header'].attrs.get('HubbleParam')

                for start in range(0, dset_groups.shape[0], chunksize):
                    end = min(start + chunksize, dset_groups.shape[0])
                    groups = dset_groups[start:end]
                    subgroups = dset_subgroups[start:end]
                    mask = np.logical_and((groups == GroupID), (subgroups == SubGroupID))
                    n_particles += np.sum(mask)

        m = np.ones(n_particles, dtype='f8') * dm_mass
        return np.multiply(m, cgs * a**aexp * h**hexp, dtype='f8')

    # Stream in datasets in chunks to match requested SubHalo coordinates/attributes.
    for fn in files:
        with h5py.File(fn, 'r') as f:
            group = f[f'PartType{itype}']
            dset_data = group[att]
            dset_groups = group['GroupNumber']
            dset_subgroups = group['SubGroupNumber']

            cgs = dset_data.attrs.get('CGSConversionFactor', 1.0)
            aexp = dset_data.attrs.get('aexp-scale-exponent', 0.0)
            hexp = dset_data.attrs.get('h-scale-exponent', 0.0)

            a = f['Header'].attrs.get('Time')
            h = f['Header'].attrs.get('HubbleParam')
            factor = cgs * (a**aexp) * (h**hexp)

            for start in range(0, dset_data.shape[0], chunksize):
                end = min(start + chunksize, dset_data.shape[0])
                groups = dset_groups[start:end]
                subgroups = dset_subgroups[start:end]
                mask = (groups == GroupID) & (subgroups == SubGroupID)

                if np.any(mask):
                    data_chunk = dset_data[start:end][mask]
                    if data_chunk.dtype not in (np.int32, np.int64):
                        data_chunk = np.multiply(data_chunk, factor, dtype='f8')
                    results.append(data_chunk)

    if results:
        if results[0].ndim > 1:
            return np.vstack(results)
        return np.concatenate(results)
    return np.array([], dtype='f8')


def read_dataset_chunked(itype, att, SnapNum, chunksize=10**6):
    """Read selected attribute for the entire snapshot with chunking."""
    snap_dir = f'extracted_snaps\\snapshot_0{SnapNum}\\RefL0100N1504'
    results = []

    def numeric_sort_key(path):
        m = re.search(r'\.(\d+)\.hdf5$', path)
        return int(m.group(1)) if m else -1

    files = sorted(glob.glob(f"{snap_dir}/**/*.hdf5", recursive=True),
                   key=numeric_sort_key)

    for fn in files:
        with h5py.File(fn, 'r') as f:
            if itype == 1 and att == 'Mass':
                n_particles = f['Header'].attrs.get('NumPart_Total')[1]
                dm_mass = f['Header'].attrs.get('MassTable')[1]

                cgs = f['PartType0/Mass'].attrs.get('CGSConversionFactor')
                aexp = f['PartType0/Mass'].attrs.get('aexp-scale-exponent')
                hexp = f['PartType0/Mass'].attrs.get('h-scale-exponent')

                a = f['Header'].attrs.get('Time')
                h = f['Header'].attrs.get('HubbleParam')
                factor = cgs * (a**aexp) * (h**hexp)

                m = np.ones(n_particles, dtype='f8') * dm_mass
                return np.multiply(m, factor, dtype='f8')

            # Stream attributes in chunks.
            dset_data = f[f'PartType{itype}/{att}']
            cgs = dset_data.attrs.get('CGSConversionFactor', 1.0)
            aexp = dset_data.attrs.get('aexp-scale-exponent', 0.0)
            hexp = dset_data.attrs.get('h-scale-exponent', 0.0)

            a = f['Header'].attrs.get('Time')
            h = f['Header'].attrs.get('HubbleParam')
            factor = cgs * (a**aexp) * (h**hexp)

            for start in range(0, dset_data.shape[0], chunksize):
                end = min(start + chunksize, dset_data.shape[0])
                data_chunk = dset_data[start:end]
                if data_chunk.dtype not in (np.int32, np.int64):
                    data_chunk = np.multiply(data_chunk, factor, dtype='f8')
                results.append(data_chunk)

    if results:
        if results[0].ndim > 1:
            return np.vstack(results)
        return np.concatenate(results)
    return np.array([], dtype='f8')


def read_dataset(itype, att, SnapNum):
    """Read dataset using file caching."""
    cachefile = f"cache/{att}_itype{itype}_snap{SnapNum}.npy"

    if os.path.exists(cachefile):
        return np.load(cachefile, allow_pickle=False)

    data = read_dataset_chunked(itype, att, SnapNum)
    np.save(cachefile, data)
    return data