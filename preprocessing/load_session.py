from pathlib import *
import numpy as np
import pandas as pd
import h5py


def read_session_h5(root, eid):
    """Read one IBL session's .h5 file from local disk. 

    Outputs one dict session with the following keys:
        spike_times       (n_spikes,) float64, seconds
        spike_unit_index  (n_spikes,) int32, units that fired each corresponding spike
        units             DataFrame, one row per unit: unit_index, unit_uuid, cluster_id, probe
        waveforms         (n_units, 40, 128) float32, mean waveform of each unit
        trials            DataFrame, one row per trial with stimulus, choice, stim times, etc.
        wheel_position    (n_samples,) float64, radians
        wheel_times       (n_samples,) float64, seconds (samples are not evenly spaced)
        attrs             dict of file metadata attributes: eid, n_units, t_start_s, t_end_s, ...
    """
    session_path = Path(root) / f'{eid}.h5'
    if not session_path.exists():
        raise FileNotFoundError(f'{session_path} not found')

    with h5py.File(session_path, "r") as f:
        session = {}
        session['spike_times'] = f['spikes']['times'][:]
        session['spike_unit_index'] = f['spikes']['unit_index'][:]
        session['units'] = _make_df(f['units'])
        session['waveforms'] = f['waveforms']['mean'][:]
        session['trials'] = _make_df(f['trials'])
        session['wheel_times'] = f['wheel']['timestamps'][:]
        session['wheel_position'] = f['wheel']['position'][:]
        session['attrs'] = dict(f.attrs)

    return session


def _make_df(group):
    """Read a flat h5 group of equal-length 1D arrays into a DataFrame (one column per array)."""
    columns = {}
    for name, dataset in group.items():
        columns[name] = dataset[:]
    return pd.DataFrame(columns)


def load_session(root, eid, ibl_qc_passed=0):
    """Reads one IBL session's .h5 file using read_session_h5(root, eid). Then matches the session's 
    units to their brain regions, coordinates, etc. with the all-session units.parquet.

    To apply IBL BWM quality controls, filter to keep only units where label >= ibl_qc_passed 
    ibl_qc_passed should be (0, 1/3, 2/3 or 1).
    
    Finally, renumber the kept units and remove spikes produced by dropped units.

    Outputs a dictionary session:
        spike_times       (n_spikes,) float64, seconds
        spike_unit_index  (n_spikes,) int32, units that fired each corresponding spike
        units             DataFrame, one row per unit with index, coordinates, unit_uuid, cluster_id, probe
        waveforms         (n_units, 40, 128) float32, mean waveform of each unit
        trials            DataFrame, one row per trial with stimulus, choice, stim times, etc.
        wheel_position    (n_samples,) float64, radians
        wheel_times       (n_samples,) float64, seconds (samples are not evenly spaced)
        attrs             dict of file metadata attributes: eid, n_units, t_start_s, t_end_s, ...
    """

    session = read_session_h5(root, eid)

    units = pd.read_parquet(Path(root) / ('units.parquet'), filters=[('eid', '==', eid)])
    units = units.sort_values('unit_index').reset_index(drop=True)

    # verify that the 
    h5_uuids = session['units']['unit_uuid'].str.decode('utf-8').to_numpy()
    if len(units) != len(h5_uuids):
        raise ValueError(f'{eid}: units.parquet has {len(units)} units, h5 has {len(h5_uuids)}')
    if not (units['unit_uuid'].to_numpy() == h5_uuids).all():
        raise ValueError(f'{eid}: unit_uuid order differs between units.parquet and h5')

    # apply IBL quality controls
    if ibl_qc_passed != 0:
        good = (units['label'] >= ibl_qc_passed).to_numpy()
    else:
        good = np.ones(len(units), dtype=bool)

    old_to_new = np.full(len(good), -1)
    old_to_new[good] = np.arange(good.sum())

    # remove dropped units and their spikes from all session data
    spike_mask = good[session['spike_unit_index']]
    session['spike_times'] = session['spike_times'][spike_mask]
    session['spike_unit_index'] = old_to_new[session['spike_unit_index'][spike_mask]]
    session['waveforms'] = session['waveforms'][good]
    session['units'] = units[good].reset_index(drop=True)

    return session
