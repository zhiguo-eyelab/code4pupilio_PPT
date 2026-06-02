#!/usr/bin/env python
# Simplified free‑viewing analysis for Pupilio 1.4.0
# Computes: fixation/saccade/blink counts, BCEA, entropy (SGE, GTE), data loss.
# Output: JSON with summary and per‑trial data.

import os
import shutil
import pandas as pd
import numpy as np
import json
from scipy.stats import chi2
from collections import Counter
from pupilio import EventDetection

# ------------- helper functions -------------
def calculate_bcea(x, y):
    """Log10 of bivariate contour ellipse area (68% confidence)."""
    if len(x) < 3:
        return np.nan
    sigma_x, sigma_y = np.std(x), np.std(y)
    if sigma_x == 0 or sigma_y == 0:
        return np.nan
    corr = np.corrcoef(x, y)[0, 1]
    chi2_val = chi2.ppf(0.682, 2)
    area = np.pi * chi2_val * sigma_x * sigma_y * np.sqrt(1 - corr**2)
    return np.log10(area) if area > 0 else np.nan

def compute_entropy(fixation_cells):
    """Stationary (SGE) and gaze transition entropy (GTE). Both >= 0."""
    if len(fixation_cells) < 2:
        return np.nan, np.nan
    total = len(fixation_cells)
    # SGE
    counts = Counter(fixation_cells)
    probs = [c/total for c in counts.values()]
    sge = -sum(p * np.log2(p) for p in probs)

    # GTE
    trans = Counter((fixation_cells[i], fixation_cells[i+1])
                    for i in range(total-1))
    from_cnt = Counter(pair[0] for pair in trans.keys())
    gte = 0.0
    for (fr, to), cnt in trans.items():
        p_from = from_cnt[fr] / total
        p_trans = cnt / from_cnt[fr]
        if p_trans > 0:
            gte += p_from * p_trans * np.log2(p_trans)
    gte = -gte   # ensure positive
    return sge, gte

# ------------- main analysis -------------
def analyze_free_viewing(data_folder, data_file):
    print(f"Analyzing {data_file} ...")

    # 1. Create a temporary folder for event files
    temp_dir = os.path.join(data_folder, 'temp_events')
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir)

    # 2. Run event detection with reasonable parameters
    ed = EventDetection()
    input_path = os.path.join(data_folder, data_file)
    # Set minimum fixation duration to 50 ms, dispersion threshold to 1.0° (if supported)
    # Adjust parameters as needed for your version of EventDetection
    try:
        ed.detect(input_path, output_dir=temp_dir, which_eye='left',
                  min_duration=50, dispersion_threshold=1.0)
    except TypeError:
        # Fallback if parameters are not accepted
        ed.detect(input_path, output_dir=temp_dir, which_eye='left')

    # 3. Load the event files (Pupilio 1.4.0 column names)
    base = data_file
    fixations = pd.read_csv(os.path.join(temp_dir, f'FIX_{base}'))
    saccades  = pd.read_csv(os.path.join(temp_dir, f'SAC_{base}'))
    blinks    = pd.read_csv(os.path.join(temp_dir, f'BLK_{base}'))

    # Pupilio 1.4.0 column names
    sac_amp_col = 'sac_amp'
    sac_peakv_col = 'peakv'
    fix_dur_col = 'duration'
    blink_dur_col = 'duration'

    print("Saccade columns:", saccades.columns.tolist())
    print(f"Using amplitude: {sac_amp_col}, peak velocity: {sac_peakv_col}")

    # 4. Load original gaze data (for triggers and gaze positions)
    df = pd.read_csv(input_path)
    df['time_sec'] = df['timestamp'] / 1_000_000   # microseconds to seconds

    # 5. Find trial boundaries (triggers 101‑130 = start, 201‑230 = end)
    start_triggers = [101 + i for i in range(30)]
    end_triggers   = [201 + i for i in range(30)]
    starts = [df[df['trigger']==t].index[0] for t in start_triggers if t in df['trigger'].values]
    ends   = [df[df['trigger']==t].index[0] for t in end_triggers   if t in df['trigger'].values]
    n_trials = min(len(starts), len(ends))
    if n_trials == 0:
        print("No trials found – check trigger numbers.")
        shutil.rmtree(temp_dir)
        return

    # 6. Prepare storage
    results = {
        'fixation_count': [], 'fixation_duration': [],
        'saccade_count': [], 'saccade_amplitude': [], 'saccade_peak_velocity': [],
        'blink_count': [], 'blink_duration': [],
        'bcea_left': [], 'bcea_right': [],
        'data_loss': [], 'sge': [], 'gte': []
    }

    # 7. Grid for entropy (4×4 cells)
    grid_x = np.linspace(0, 1920, 5)
    grid_y = np.linspace(0, 1080, 5)
    def cell(x, y):
        ix = np.digitize(x, grid_x) - 1
        iy = np.digitize(y, grid_y) - 1
        return (ix, iy) if 0 <= ix < 4 and 0 <= iy < 4 else None

    # 8. Process each trial
    for i in range(n_trials):
        trial = df.loc[starts[i]:ends[i]].copy()
        if trial.empty:
            continue

        # ---- Gaze in degrees (for BCEA) ----
        if 'left_eye_pixels_per_degree_x' in trial.columns:
            left_x_deg = trial['left_eye_gaze_position_x'] / trial['left_eye_pixels_per_degree_x']
            left_y_deg = trial['left_eye_gaze_position_y'] / trial['left_eye_pixels_per_degree_y']
            right_x_deg = trial['right_eye_gaze_position_x'] / trial['right_eye_pixels_per_degree_x']
            right_y_deg = trial['right_eye_gaze_position_y'] / trial['right_eye_pixels_per_degree_y']
        else:
            # Fallback: assume 56 pixels per degree
            left_x_deg = trial['left_eye_gaze_position_x'] / 56.0
            left_y_deg = trial['left_eye_gaze_position_y'] / 56.0
            right_x_deg = trial['right_eye_gaze_position_x'] / 56.0
            right_y_deg = trial['right_eye_gaze_position_y'] / 56.0

        # ---- Data loss (binocular average) ----
        left_x = trial['left_eye_gaze_position_x']
        left_y = trial['left_eye_gaze_position_y']
        right_x = trial['right_eye_gaze_position_x']
        right_y = trial['right_eye_gaze_position_y']
        gaze_x = (left_x + right_x) / 2
        gaze_y = (left_y + right_y) / 2
        valid = np.isfinite(gaze_x) & np.isfinite(gaze_y)
        loss = 100 * (1 - valid.sum() / len(trial)) if len(trial) > 0 else 100
        results['data_loss'].append(loss)

        # ---- Time window for this trial (seconds) ----
        t0 = trial['time_sec'].iloc[0]
        t1 = trial['time_sec'].iloc[-1]

        # ---- Fixations ----
        f = fixations[(fixations['offset'] > t0) & (fixations['onset'] < t1)]
        results['fixation_count'].append(len(f))
        if len(f) > 0:
            results['fixation_duration'].append(f[fix_dur_col].mean())
        else:
            results['fixation_duration'].append(np.nan)

        # ---- Saccades ----
        s = saccades[(saccades['offset'] > t0) & (saccades['onset'] < t1)]
        results['saccade_count'].append(len(s))
        if len(s) > 0:
            results['saccade_amplitude'].append(s[sac_amp_col].mean())
            results['saccade_peak_velocity'].append(s[sac_peakv_col].mean())
        else:
            results['saccade_amplitude'].append(np.nan)
            results['saccade_peak_velocity'].append(np.nan)

        # ---- Blinks ----
        b = blinks[(blinks['offset'] > t0) & (blinks['onset'] < t1)]
        results['blink_count'].append(len(b))
        if len(b) > 0:
            results['blink_duration'].append(b[blink_dur_col].sum())
        else:
            results['blink_duration'].append(np.nan)

        # ---- BCEA (left and right eyes) ----
        left_valid = np.isfinite(left_x_deg) & np.isfinite(left_y_deg)
        right_valid = np.isfinite(right_x_deg) & np.isfinite(right_y_deg)
        results['bcea_left'].append(calculate_bcea(left_x_deg[left_valid], left_y_deg[left_valid]))
        results['bcea_right'].append(calculate_bcea(right_x_deg[right_valid], right_y_deg[right_valid]))

        # ---- Entropy (based on fixation centers) ----
        cells_list = []
        for _, fix in f.iterrows():
            cx = (fix['start_x'] + fix['end_x']) / 2
            cy = (fix['start_y'] + fix['end_y']) / 2
            c = cell(cx, cy)
            if c is not None:
                cells_list.append(c)
        sge, gte = compute_entropy(cells_list)
        results['sge'].append(sge)
        results['gte'].append(gte)

    # 9. Compute summary statistics
    def mean_std(arr):
        return np.nanmean(arr), np.nanstd(arr)

    summary = {
        'n_trials': n_trials,
        'mean_fixation_count': mean_std(results['fixation_count'])[0],
        'std_fixation_count': mean_std(results['fixation_count'])[1],
        'mean_fixation_duration_ms': mean_std(results['fixation_duration'])[0],
        'std_fixation_duration_ms': mean_std(results['fixation_duration'])[1],
        'mean_saccade_count': mean_std(results['saccade_count'])[0],
        'std_saccade_count': mean_std(results['saccade_count'])[1],
        'mean_saccade_amplitude_deg': mean_std(results['saccade_amplitude'])[0],
        'std_saccade_amplitude_deg': mean_std(results['saccade_amplitude'])[1],
        'mean_saccade_peak_velocity': mean_std(results['saccade_peak_velocity'])[0],
        'std_saccade_peak_velocity': mean_std(results['saccade_peak_velocity'])[1],
        'mean_blink_count': mean_std(results['blink_count'])[0],
        'std_blink_count': mean_std(results['blink_count'])[1],
        'mean_blink_duration_ms': mean_std(results['blink_duration'])[0],
        'std_blink_duration_ms': mean_std(results['blink_duration'])[1],
        'mean_bcea_left_log_deg2': mean_std(results['bcea_left'])[0],
        'std_bcea_left_log_deg2': mean_std(results['bcea_left'])[1],
        'mean_bcea_right_log_deg2': mean_std(results['bcea_right'])[0],
        'std_bcea_right_log_deg2': mean_std(results['bcea_right'])[1],
        'mean_data_loss_percent': mean_std(results['data_loss'])[0],
        'std_data_loss_percent': mean_std(results['data_loss'])[1],
        'mean_sge_bits': mean_std(results['sge'])[0],
        'std_sge_bits': mean_std(results['sge'])[1],
        'mean_gte_bits': mean_std(results['gte'])[0],
        'std_gte_bits': mean_std(results['gte'])[1],
        # per‑trial data (lists, None for NaN)
        'fixation_count_per_trial': [float(x) if pd.notna(x) else None for x in results['fixation_count']],
        'fixation_duration_per_trial': [float(x) if pd.notna(x) else None for x in results['fixation_duration']],
        'saccade_count_per_trial': [float(x) if pd.notna(x) else None for x in results['saccade_count']],
        'saccade_amplitude_per_trial': [float(x) if pd.notna(x) else None for x in results['saccade_amplitude']],
        'saccade_peak_velocity_per_trial': [float(x) if pd.notna(x) else None for x in results['saccade_peak_velocity']],
        'blink_count_per_trial': [float(x) if pd.notna(x) else None for x in results['blink_count']],
        'blink_duration_per_trial': [float(x) if pd.notna(x) else None for x in results['blink_duration']],
        'bcea_left_per_trial': [float(x) if pd.notna(x) else None for x in results['bcea_left']],
        'bcea_right_per_trial': [float(x) if pd.notna(x) else None for x in results['bcea_right']],
        'data_loss_per_trial': [float(x) if pd.notna(x) else None for x in results['data_loss']],
        'sge_per_trial': [float(x) if pd.notna(x) else None for x in results['sge']],
        'gte_per_trial': [float(x) if pd.notna(x) else None for x in results['gte']],
    }

    # 10. Save JSON output
    out_dir = os.path.join('.', 'results')
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"{data_file[:-4]}_analysis.json")
    with open(out_file, 'w') as f:
        json.dump(summary, f, indent=2)

    # 11. Clean up temporary folder
    shutil.rmtree(temp_dir)

    print(f"Analysis saved to {out_file}")

# ------------- run -------------
if __name__ == '__main__':
    # Example – change these two lines
    data_folder = 'data'
    data_file   = 'picture_viewing.csv'
    analyze_free_viewing(data_folder, data_file)