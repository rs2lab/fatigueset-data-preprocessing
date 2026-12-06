#!/usr/bin/env python3
"""Windowed statistics of FatigueSet's wearable streams, with fatigue labels, one CSV per participant and session.

Every window starts on a grid from the session's first sensor sample. Self-reports are moved onto that clock (their
times count from the `start_experiment` marker), and each window takes the report whose stretch holds its midpoint.
The activity intensity of a session comes from metadata.csv (the study counterbalanced the order).
"""
import argparse
import multiprocessing as mp
import os
import sys
from glob import glob

import numpy as np
import pandas as pd

# Raw streams: statistics of their samples in each window.
INTERESTING_SENSORS_KIND = {
    'ear_ppg_left.csv': ['green', 'ir', 'red'],
    'ear_ppg_right.csv': ['green', 'ir', 'red'],
    'forehead_eeg_alpha_abs.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'forehead_eeg_beta_abs.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'forehead_eeg_delta_abs.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'forehead_eeg_gamma_abs.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'forehead_eeg_raw.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'forehead_eeg_theta_abs.csv': ['TP9', 'AF7', 'AF8', 'TP10'],
    'chest_raw_breathing.csv': ['breathing_waveform'],
    'chest_raw_ecg.csv': ['ecg_waveform'],
    'wrist_eda.csv': ['eda'],  # electrodermal activity
    'wrist_skin_temperature.csv': ['temp'],
    'wrist_bvp.csv': ['bvp'],  # PPG blood volume pulse
}

# Physiology the devices already derived (heart and breathing rate, HRV, beat and breath intervals).
DERIVED_SENSORS_KIND = {
    'chest_physiology_summary.csv': ['hr', 'br', 'hrv'],
    'chest_rr_interval.csv': ['duration'],
    'chest_bb_interval.csv': ['duration'],
    'wrist_hr.csv': ['hr'],
    'wrist_ibi.csv': ['duration'],
}

# Values the dataset's README marks invalid, per file and column.
INVALID = {
    'chest_raw_ecg.csv': {'ecg_waveform': [4095]},
    'chest_raw_breathing.csv': {'breathing_waveform': [0, 16777216]},
    'chest_physiology_summary.csv': {'hrv': [65535]},
}
# The chest summary's reliability flags: a value is dropped where its flag says unreliable.
UNRELIABLE = {'hr': 'is_hr_unreliable', 'br': 'is_br_unreliable', 'hrv': 'is_hrv_unreliable'}

STATS = ['min', 'max', 'std', 'mean', 'median']
INTENSITIES = ('low', 'medium', 'high')


def read_stream(file_path: str, columns: list) -> pd.DataFrame:
    """A stream indexed by time; corrupted values (text in a number column) and invalid ones become missing."""
    df = pd.read_csv(file_path, low_memory=False)
    name = os.path.basename(file_path)
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df.loc[df[col].isin(INVALID.get(name, {}).get(col, [])), col] = np.nan
        flag = UNRELIABLE.get(col)
        if name == 'chest_physiology_summary.csv' and flag in df:
            df.loc[pd.to_numeric(df[flag], errors='coerce') == 1, col] = np.nan
    df.index = pd.to_datetime(df['timestamp'], unit='ms')
    return df[columns]


def window_stats(df: pd.DataFrame, secs: int, origin: pd.Timestamp) -> pd.DataFrame:
    """Tumbling-window statistics on a grid that starts at `origin`, columns named `<column>_<stat>`."""
    windowed = df.resample(f'{secs}s', origin=origin).agg({col: STATS for col in df.columns})
    windowed.columns = [f'{col}_{stat}' for col, stat in windowed.columns]
    return windowed


def load_sensors(session_path: str, window_secs: int) -> pd.DataFrame:
    """Every stream's window statistics, aligned on the first sensor sample; `from_start_timestamp_secs` is each
    window's start on that clock."""
    streams = {}
    for sensor_file, columns in {**INTERESTING_SENSORS_KIND, **DERIVED_SENSORS_KIND}.items():
        file_path = os.path.join(session_path, sensor_file)
        if os.path.exists(file_path):
            streams[sensor_file.replace('.csv', '')] = read_stream(file_path, columns)
    streams = {name: df for name, df in streams.items() if not df.empty}
    if not streams:
        return pd.DataFrame()
    origin = min(df.index.min() for df in streams.values())
    data = pd.concat([window_stats(df, window_secs, origin).add_prefix(f'{name}_') for name, df in streams.items()],
                     axis=1, sort=True)
    data['from_start_timestamp_secs'] = (data.index - origin).total_seconds()
    data.attrs['origin_ms'] = origin.value // 1_000_000
    return data


def reports_on_sensor_clock(session_path: str, origin_ms: int) -> pd.DataFrame:
    """The session's self-reports, `t` in seconds on the sensors' clock (the dataset counts them from
    start_experiment)."""
    markers = pd.read_csv(os.path.join(session_path, 'exp_markers.csv'), encoding='utf-8-sig')
    start_ms = float(markers.loc[markers['eventMarker'] == 'start_experiment', 'utcTime'].iloc[0])
    reports = pd.read_csv(os.path.join(session_path, 'exp_fatigue.csv'))
    reports['t'] = reports['mentalFatigueAnswerTime'] + (start_ms - origin_ms) / 1000
    return reports.sort_values('t')


def first_sample_ms(session_path: str) -> int:
    """The session's first sensor sample, in ms: the origin `load_sensors` aligns the windows on."""
    firsts = []
    for sensor_file in {**INTERESTING_SENSORS_KIND, **DERIVED_SENSORS_KIND}:
        file_path = os.path.join(session_path, sensor_file)
        if os.path.exists(file_path):
            times = pd.to_numeric(pd.read_csv(file_path, usecols=['timestamp'])['timestamp'], errors='coerce')
            firsts.append(times.min())
    return int(np.nanmin(firsts))


def report_scores(times: pd.Series, window_secs: int, reports: pd.DataFrame) -> np.ndarray:
    """Each window's report: the first answered at or after its midpoint, the last one after it."""
    k = np.searchsorted(reports['t'].to_numpy(), times.to_numpy() + window_secs / 2, side='left')
    return reports['mentalFatigueScore'].to_numpy()[np.minimum(k, len(reports) - 1)]


def read_metadata(data_path: str) -> pd.DataFrame:
    """Participant -> session id of each activity intensity (metadata.csv)."""
    meta = pd.read_csv(os.path.join(data_path, 'metadata.csv'), dtype=str, encoding='utf-8-sig')
    return meta.set_index('participant_id')


def intensity(metadata: pd.DataFrame, uid: str, session_id: str) -> str:
    row = metadata.loc[uid]
    return next(level for level in INTENSITIES if row[f'{level}_session'] == session_id)


def sessions_of(user_path: str) -> list:
    return sorted(os.path.basename(p) for p in glob(os.path.join(user_path, '[0-9]*')) if os.path.isdir(p))


def user_fatigue_median(user_path: str) -> float:
    """The median of every mental fatigue report the participant gave, over all sessions."""
    scores = [pd.read_csv(os.path.join(user_path, s, 'exp_fatigue.csv'))['mentalFatigueScore']
              for s in sessions_of(user_path)]
    return pd.concat(scores).median()


def load_session(user_path: str, session_id: str, window_secs: int, metadata: pd.DataFrame,
                 drop_first_30_secs: bool = True, fatigue_median: float = None) -> pd.DataFrame:
    """One session's windows with its labels:
    psycho_fatigue          1 when the report is above the participant's median over all sessions;
    psycho_fatigue_session  1 when the report is above this session's first report (more tired than at its start);
    activity_intensity      low, medium or high (metadata.csv);
    physio_fatigue          1 on the high-intensity session, 0 on the low one, empty on the medium one."""
    session_path = os.path.join(user_path, session_id)
    data = load_sensors(session_path, window_secs)
    if data.empty:
        return data
    reports = reports_on_sensor_clock(session_path, data.attrs['origin_ms'])
    median = user_fatigue_median(user_path) if fatigue_median is None else fatigue_median
    scores = report_scores(data['from_start_timestamp_secs'], window_secs, reports)
    data['psycho_fatigue'] = (scores > median).astype(int)
    data['psycho_fatigue_session'] = (scores > reports['mentalFatigueScore'].iloc[0]).astype(int)
    level = intensity(metadata, os.path.basename(user_path.rstrip('/')), session_id)
    data['activity_intensity'] = level
    data['physio_fatigue'] = {'low': 0, 'high': 1}.get(level, np.nan)
    if drop_first_30_secs:
        data = data[data['from_start_timestamp_secs'] > 30]
    return data.reset_index(drop=True)


def write_reports(data_path: str, data_save_dir: str) -> str:
    """reports.csv: every self-report, `t` in seconds on its session's sensor clock (as the windows'
    from_start_timestamp_secs), its mental and physical fatigue scores and the session's activity intensity."""
    metadata, rows = read_metadata(data_path), []
    for user_path in sorted(p for p in glob(os.path.join(data_path, '[0-9]*')) if os.path.isdir(p)):
        uid = os.path.basename(user_path)
        for session_id in sessions_of(user_path):
            session_path = os.path.join(user_path, session_id)
            reports = reports_on_sensor_clock(session_path, first_sample_ms(session_path))
            rows.append(pd.DataFrame({'participant_id': uid, 'session_id': session_id,
                                      'measurement': reports['measurementNumber'], 't': reports['t'],
                                      'mental': reports['mentalFatigueScore'],
                                      'physical': reports['physicalFatigueScore'],
                                      'intensity': intensity(metadata, uid, session_id)}))
    os.makedirs(data_save_dir, exist_ok=True)
    out = os.path.join(data_save_dir, 'reports.csv')
    pd.concat(rows).to_csv(out, index=False)
    return out


def process_session(user_path: str, session_id: str, window_secs: int, metadata: pd.DataFrame,
                    data_save_dir: str, drop_first_30_secs: bool) -> str:
    """Writes one session's CSV; returns None, or what failed."""
    uid = os.path.basename(user_path.rstrip('/'))
    try:
        data = load_session(user_path, session_id, window_secs, metadata, drop_first_30_secs)
        file_path = os.path.join(data_save_dir, f'{uid}_{session_id}.csv')
        data.to_csv(file_path, index=False)
        print(f"Saved {file_path}")
        return None
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return f"{uid}_{session_id}: {e}"


def process_all(data_path: str, window_secs: int, data_save_dir: str, num_cores: int = 2,
                drop_first_30_secs: bool = True) -> list:
    """Every participant's every session; returns the failures."""
    save_dir = os.path.join(data_save_dir, f"{window_secs}s")
    os.makedirs(save_dir, exist_ok=True)
    metadata = read_metadata(data_path)
    tasks = [(user_path, session_id, window_secs, metadata, save_dir, drop_first_30_secs)
             for user_path in sorted(glob(os.path.join(data_path, '[0-9]*'))) if os.path.isdir(user_path)
             for session_id in sessions_of(user_path)]
    with mp.Pool(processes=min(mp.cpu_count(), num_cores)) as pool:
        return [failure for failure in pool.starmap(process_session, tasks) if failure]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to the data directory")
    parser.add_argument("--window_secs", type=int, required=True, help="Window size in seconds")
    parser.add_argument("--drop_first_30_secs", action=argparse.BooleanOptionalAction, default=True,
                        help="Drop the first 30 seconds of each session (--no-drop_first_30_secs keeps them)")
    parser.add_argument("--data_save_dir", type=str, required=True, help="Path to save the data")
    parser.add_argument("--num_cores", type=int, default=2, help="Number of CPU cores to use")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    failures = process_all(args.data_path, args.window_secs, args.data_save_dir, args.num_cores,
                           args.drop_first_30_secs)
    print(f"Saved {write_reports(args.data_path, args.data_save_dir)}")
    for failure in failures:
        print(f"Failed {failure}", file=sys.stderr)
    sys.exit(1 if failures else 0)
