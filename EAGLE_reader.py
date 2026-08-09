import gc
import numpy as np
import astropy.units as u
import eagleSqlTools as sql
from read_dataset import *

con = sql.connect("***")
cms = u.cm / u.s
kms = u.km / u.s


def readParticleData(GroupNumber, SnapNum, SubGroupNumber=0):
    """Extract subhalo and particle data from EAGLE simulation."""
    identity = {
        'GroupNumber': GroupNumber,
        'SnapNum': SnapNum,
        'SubGroupNumber': SubGroupNumber
    }
    # Query database to retrieve aggregate subhalo property parameters.
    query = "SELECT \
        SH.GalaxyID as ID, \
        SH.SnapNum as SnapNum, \
        SH.GroupNumber as GroupNumber, \
        SH.SubGroupNumber as SubGroupNumber, \
        SH.CentreOfPotential_x as Xc, \
        SH.CentreOfPotential_y as Yc, \
        SH.CentreOfPotential_z as Zc, \
        SH.HalfMassRad_Star as phys_hmr, \
        SH.MassType_DM as DMMass, \
        SH.Mass as SubMass, \
        SH.MassType_Star as StarMass,\
        SH.StarFormationRate as SubSFR, \
        SH.StellarVelDisp as VelDisp, \
        mag.u_nodust as u_mag, \
        mag.g_nodust as g_mag, \
        mag.r_nodust as r_mag, \
        mag.i_nodust as i_mag, \
        mag.z_nodust as z_mag \
    FROM \
        RefL0100N1504_SubHalo as SH, \
        RefL0100N1504_Magnitudes as mag, \
        RefL0100N1504_FOF as FOF \
    WHERE \
        SH.GroupNumber = %(GroupNumber)i and\
        SH.GroupID = FOF.GroupID and\
        SH.SnapNum = %(SnapNum)i and\
        SH.SnapNum = mag.SnapNum and\
        SH.SnapNum = FOF.SnapNum and\
        SH.Spurious = 0 and\
        SH.SubgroupNumber = %(SubGroupNumber)i and\
        SH.GalaxyID = mag.GalaxyID" % identity

    subhalo_data = sql.execute_query(con, query)

    Mags = [
        subhalo_data['u_mag'], subhalo_data['g_mag'], subhalo_data['r_mag'],
        subhalo_data['i_mag'], subhalo_data['z_mag']
    ]
    header = read_header(SnapNum)
    scale_factor = header['a']
    z = round((1 / scale_factor) - 1, 2)
    h = header['h']

    # Load particle data profiles using raw HDF5 reader calls.
    a1 = read_galaxy(0, 'Coordinates', GroupNumber, SnapNum, SubGroupNumber)
    a2 = read_galaxy(0, 'Mass', GroupNumber, SnapNum, SubGroupNumber)
    GasData = np.zeros(len(a1), dtype=[('Coordinates', 'f8', (3,)), ('Mass', 'f8')])
    GasData['Coordinates'], GasData['Mass'] = a1, a2

    a1 = read_galaxy(4, 'Coordinates', GroupNumber, SnapNum, SubGroupNumber)
    a2 = read_galaxy(4, 'Mass', GroupNumber, SnapNum, SubGroupNumber)
    a3 = read_galaxy(4, 'Velocity', GroupNumber, SnapNum, SubGroupNumber)
    StarData = np.zeros(
        len(a1), dtype=[('Coordinates', 'f8', (3,)), ('Mass', 'f8'), ('Velocity', 'f8', (3,))]
    )
    StarData['Coordinates'], StarData['Mass'], StarData['Velocity'] = a1, a2, a3

    a1 = read_galaxy(1, 'Coordinates', GroupNumber, SnapNum, SubGroupNumber)
    a2 = read_galaxy(1, 'Velocity', GroupNumber, SnapNum, SubGroupNumber)
    DMLen = len(a1)
    a3 = np.ones(DMLen, dtype='f8') * subhalo_data['DMMass'] / DMLen * u.Msun.to(u.g)
    DMData = np.zeros(
        DMLen, dtype=[('Coordinates', 'f8', (3,)), ('Mass', 'f8'), ('Velocity', 'f8', (3,))]
    )
    DMData['Coordinates'], DMData['Velocity'], DMData['Mass'] = a1, a2, a3
    del a1, a2, a3

    StarCoords = StarData['Coordinates']
    StarMasses = StarData['Mass']
    StarMetallicity = read_galaxy(4, "Metallicity", GroupNumber, SnapNum, SubGroupNumber)
    StarAge = read_galaxy(4, "StellarFormationTime", GroupNumber, SnapNum, SubGroupNumber)
    StarInitialMass = read_galaxy(4, "InitialMass", GroupNumber, SnapNum, SubGroupNumber)
    StarVelocities = StarData['Velocity']

    GasCoords, GasMasses = GasData["Coordinates"], GasData["Mass"]
    DMCoords, DMMasses = DMData["Coordinates"], DMData["Mass"]

    Mpc_to_cm = u.Mpc.to(u.cm)
    boxsize = header['boxsize'] * scale_factor / h * Mpc_to_cm

    def wrap_coords(coords, boxsize, centre):
        # Wrap coordinates periodically matching box borders.
        wrapped = np.mod(coords - centre + boxsize * 0.5, boxsize) - boxsize * 0.5 + centre
        return wrapped

    dx_stars, dy_stars, dz_stars = StarCoords.T
    dx_dm, dy_dm, dz_dm = DMCoords.T
    dx_gas, dy_gas, dz_gas = GasCoords.T

    Xc = subhalo_data["Xc"] * Mpc_to_cm * scale_factor
    Yc = subhalo_data["Yc"] * Mpc_to_cm * scale_factor
    Zc = subhalo_data["Zc"] * Mpc_to_cm * scale_factor
    centre = np.array([Xc, Yc, Zc])

    coord_stars = wrap_coords(StarCoords, boxsize, centre)
    dist_star = np.linalg.norm(coord_stars - centre, axis=1)

    coord_dm = wrap_coords(DMCoords, boxsize, centre)
    dist_dm = np.linalg.norm(coord_dm - centre, axis=1)

    coord_gas = wrap_coords(GasCoords, boxsize, centre)
    dist_gas = np.linalg.norm(coord_gas - centre, axis=1)

    mass_star = StarMasses
    star = np.array([dist_star, mass_star]).T

    mass_gas = GasMasses
    gas = np.array([dist_gas, mass_gas]).T

    mass_dm = DMMasses
    dm = np.array([dist_dm, mass_dm]).T

    # Compute custom half-mass radius using combined particle profiles.
    ptcl = np.vstack([star, dm, gas])
    ptcl = ptcl[ptcl[:, 0].argsort()]

    msum = np.cumsum(ptcl[:, 1])
    index = np.searchsorted(msum, msum[-1] / 2)
    hmr = (ptcl[index, 0] + ptcl[index + 1, 0]) / 2

    hmr_dm_mask = np.where(dist_dm < subhalo_data["phys_hmr"])
    DMMassHMR = np.sum(DMMasses[hmr_dm_mask])

    hmr_gas_mask = np.where(dist_gas < subhalo_data["phys_hmr"])
    gasMassHMR = np.sum(GasMasses[hmr_gas_mask])

    hmr_star_mask = np.where(dist_star < subhalo_data["phys_hmr"])
    starMassHMR = np.sum(StarMasses[hmr_star_mask])

    # Structure outputs inside result databases (quantities in cgs units).
    fields = {
        'id': GroupNumber,
        'sub_id': SubGroupNumber,
        'SnapNum': subhalo_data['SnapNum'],
        'redshift': z,
        'boxsize': boxsize * u.cm.to(u.kpc) / scale_factor,
        'halfmassrad_stars': subhalo_data["phys_hmr"],
        'len_dm': DMLen,
        'mass_gas': np.sum(GasMasses) * u.g.to(u.Msun),
        'mass_stars': np.sum(StarMasses) * u.g.to(u.Msun),
        'mass_dm': subhalo_data['DMMass'],
        'mass': subhalo_data["SubMass"],
        'MassHMR': msum[-1] * u.g.to(u.Msun),
        'DMMassHMR': DMMassHMR * u.g.to(u.Msun),
        'GasMassHMR': gasMassHMR * u.g.to(u.Msun),
        'StarMassHMR': starMassHMR * u.g.to(u.Msun),
        'Mags': Mags,
        'VelDisp': subhalo_data["VelDisp"],
        'sfr': subhalo_data["SubSFR"],
        'sub_hmr': hmr * u.cm.to(u.kpc),
        'pos_x': Xc * u.cm.to(u.kpc),
        'pos_y': Yc * u.cm.to(u.kpc),
        'pos_z': Zc * u.cm.to(u.kpc),
        'centre': centre * u.cm.to(u.kpc),
    }
    f = {
        'pt4_coord': {
            'dx_stars': dx_stars * u.cm.to(u.kpc),
            'dy_stars': dy_stars * u.cm.to(u.kpc),
            'dz_stars': dz_stars * u.cm.to(u.kpc),
            'wrp_coords': coord_stars * u.cm.to(u.kpc),
            'rr_stars': dist_star * u.cm.to(u.kpc)
        },
        'pt1_coord': {
            'dx_dm': dx_dm * u.cm.to(u.kpc),
            'dy_dm': dy_dm * u.cm.to(u.kpc),
            'dz_dm': dz_dm * u.cm.to(u.kpc),
            'wrp_coords': coord_dm * u.cm.to(u.kpc),
            'rr_stars': dist_dm * u.cm.to(u.kpc)
        },
        'pt0_coord': {
            'dx_gas': dx_gas * u.cm.to(u.kpc),
            'dy_gas': dy_gas * u.cm.to(u.kpc),
            'dz_gas': dz_gas * u.cm.to(u.kpc),
            'wrp_coords': coord_gas * u.cm.to(u.kpc),
            'rr_stars': dist_gas * u.cm.to(u.kpc)
        },
        'pt4_masses': StarMasses * u.g.to(u.Msun),
        'pt1_masses': DMMasses * u.g.to(u.Msun),
        'pt0_masses': GasMasses * u.g.to(u.Msun),
        'pt4_velocities': StarVelocities * cms.to(kms),
        'pt4_metallicity': StarMetallicity,
        'pt4_age': StarAge,
        'pt4_initialmass': StarInitialMass * u.g.to(u.Msun),
        'fields': fields,
    }

    gc.collect()

    return f