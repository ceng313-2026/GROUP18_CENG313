"""Data loading and preprocessing utilities for the CMI BFRB detection project."""

import pandas as pd
import numpy as np


def load_train(data_dir="data"):
    """Load the training sensor data and participant demographics."""
    train = pd.read_csv(f"{data_dir}/train.csv")
    demo = pd.read_csv(f"{data_dir}/train_demographics.csv")
    return train, demo


def get_sensor_groups(df):
    """Return column names grouped by sensor type."""
    return {
        "IMU": [c for c in df.columns if c.startswith(("acc_", "rot_"))],
        "Thermopile": [c for c in df.columns if c.startswith("thm_")],
        "ToF": [c for c in df.columns if c.startswith("tof_")],
    }

def get_sequence_labels(df):
    """Return one row per sequence with its gesture, sequence type and subject."""
    return df.groupby("sequence_id")[["gesture", "sequence_type", "subject"]].first()


def extract_features(df, feature_cols):
    """Summarize each sequence into one row using statistics of the given columns."""
    agg = df.groupby("sequence_id")[feature_cols].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{col}_{stat}" for col, stat in agg.columns]
    return agg

def summarize_tof(df):
    """Summarize each ToF sensor's 64 pixels at every time step into two values:
    mean distance of detected pixels and fraction of pixels with no detection (-1)."""
    summary = df[["sequence_id"]].copy()
    for i in range(1, 6):
        cols = [f"tof_{i}_v{j}" for j in range(64)]
        values = df[cols]
        summary[f"tof_{i}_mean"] = values.replace(-1, np.nan).mean(axis=1)
        summary[f"tof_{i}_nodetect"] = (values == -1).sum(axis=1) / values.notna().sum(axis=1)
    return summary


def select_tail(df, tail_frac=0.4):
    """Return the last `tail_frac` of the rows of each sequence.
    Rows are assumed to be in time order within each sequence."""
    position = df.groupby("sequence_id").cumcount()
    length = df.groupby("sequence_id")["sequence_id"].transform("size")
    return df[position >= length * (1 - tail_frac)]


def extract_tail_features(df, feature_cols, tail_frac=0.4):
    """Summary statistics of the last `tail_frac` of each sequence, which mostly covers the gesture phase."""
    features = extract_features(select_tail(df, tail_frac), feature_cols)
    features.columns = [f"{col}_tail" for col in features.columns]
    return features


def compute_motion_channels(df, gravity=9.81):
    """Derive new time-step channels from the raw acceleration and orientation:
    - acc_mag: acceleration magnitude, independent of how the wrist is oriented
    - lin_acc_x/y/z, lin_acc_mag: acceleration with gravity removed, i.e. the movement itself
    - jerk_mag: magnitude of the change in acceleration between consecutive time steps

    Gravity is rotated from the world frame into the sensor frame with the orientation
    quaternion and subtracted. Where the quaternion is missing, lin_acc_* is NaN."""
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)
    quat = df[["rot_w", "rot_x", "rot_y", "rot_z"]].to_numpy(dtype=float)

    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    norm[norm == 0] = np.nan
    w, x, y, z = (quat / norm).T
    gravity_sensor = gravity * np.column_stack([
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x**2 + y**2),
    ])
    lin_acc = acc - gravity_sensor

    channels = df[["sequence_id"]].copy()
    channels["acc_mag"] = np.linalg.norm(acc, axis=1)
    for i, axis in enumerate("xyz"):
        channels[f"lin_acc_{axis}"] = lin_acc[:, i]
    channels["lin_acc_mag"] = np.linalg.norm(lin_acc, axis=1)

    # The first time step of each sequence has no previous step, so its jerk is NaN
    acc_diff = df.groupby("sequence_id")[["acc_x", "acc_y", "acc_z"]].diff()
    channels["jerk_mag"] = np.linalg.norm(acc_diff.to_numpy(dtype=float), axis=1)
    return channels


def _rhythm_stats(signal, min_steps=8):
    """Dominant frequency, its share of the spectral power, and zero-crossing rate of one signal."""
    signal = signal[~np.isnan(signal)]
    if len(signal) < min_steps:
        return np.nan, np.nan, np.nan

    # Remove the linear trend so that slow drift is not mistaken for a rhythm
    t = np.arange(len(signal))
    signal = signal - np.polyval(np.polyfit(t, signal, 1), t)
    if np.std(signal) < 1e-6:
        return np.nan, np.nan, np.nan

    zero_crossing_rate = np.mean(np.diff(np.signbit(signal).astype(int)) != 0)

    # Zero-padding to at least 128 points gives short and long tails a similar frequency grid
    n_fft = max(128, len(signal))
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft)
    peak = np.argmax(power)
    near_peak = np.abs(freqs - freqs[peak]) <= 2 / len(signal)
    return freqs[peak], power[near_peak].sum() / power.sum(), zero_crossing_rate


def extract_rhythm_features(df, feature_cols, tail_frac=0.4):
    """Describe the repetition rhythm (e.g. scratching) in the last `tail_frac` of each sequence.
    For each channel:
    - domfreq: dominant frequency in cycles per time step (0 to 0.5)
    - dompower: share of the spectral power around that frequency; high for regular repetition
    - zcr: how often the detrended signal crosses zero per time step"""
    tail = select_tail(df, tail_frac)
    rows = {}
    for seq_id, values in tail.groupby("sequence_id")[feature_cols]:
        values = values.to_numpy(dtype=float)
        rows[seq_id] = [stat for i in range(len(feature_cols)) for stat in _rhythm_stats(values[:, i])]

    columns = [f"{col}_{stat}_tail" for col in feature_cols for stat in ("domfreq", "dompower", "zcr")]
    features = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    features.index.name = "sequence_id"
    return features
