#!/usr/bin/env python
# Simplified VisMET analysis – for beginners
# Computes: dwell time in AOI, first fixation latency, fixation count, data loss.
# Uses pupilio.EventDetection – no custom event detection needed.

import os
import shutil
import pandas as pd
import numpy as np
import json
from pupilio import EventDetection

# ----------------------------------------------------------------------
# Configuration – students change these two lines
data_folder = 'data'           # folder containing the CSV file
data_file   = 'vmt_E0197_20260123103814.csv' # your VisMET CSV file
# ----------------------------------------------------------------------

# 1. Load the raw gaze data
df = pd.read_csv(os.path.join(data_folder, data_file))
df['time_sec'] = df['timestamp'] / 1_000_000   # microseconds → seconds

# 2. Run event detection (fixations, saccades, blinks)
temp_dir = os.path.join(data_folder, 'temp_events')
if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)
os.makedirs(temp_dir)

ed = EventDetection()
input_path = os.path.join(data_folder, data_file)
ed.detect(input_path, output_dir=temp_dir, which_eye='left')

# 3. Load fixation events
fixations = pd.read_csv(os.path.join(temp_dir, f'FIX_{data_file}'))

# 4. Find trial boundaries using triggers:
#    start triggers: 121 to 130, end triggers: 131 to 140
start_triggers = list(range(121, 131))   # 121,122,...,130
end_triggers   = list(range(131, 141))   # 131,132,...,140

starts = []
for t in start_triggers:
    idx = df[df['trigger'] == t].index
    if len(idx) > 0:
        starts.append(idx[0])
ends = []
for t in end_triggers:
    idx = df[df['trigger'] == t].index
    if len(idx) > 0:
        ends.append(idx[0])

n_trials = min(len(starts), len(ends))
if n_trials == 0:
    print("No trials found – check trigger numbers in your CSV.")
    shutil.rmtree(temp_dir)
    exit()

print(f"Found {n_trials} trials.")

# 5. Define AOI polygons (same as original – 10 rectangles)
#    Each AOI is given as a list of (x,y) corners.
aoi_coords = [
    [(876, 579), (1625, 579), (1625, 921), (876, 921)],
    [(1278, 135), (1680, 135), (1680, 945), (1278, 945)],
    [(1145, 335), (1410, 335), (1410, 780), (1145, 780)],
    [(1200, 400), (1600, 400), (1600, 925), (1200, 925)],
    [(700, 595), (990, 595), (990, 805), (700, 805)],
    [(430, 665), (1200, 665), (1200, 945), (430, 945)],
    [(1200, 135), (1680, 135), (1680, 455), (1200, 455)],
    [(1250, 135), (1680, 135), (1680, 945), (1250, 945)],
    [(1140, 575), (1680, 575), (1680, 945), (1140, 945)],
    [(1100, 385), (1340, 385), (1340, 615), (1100, 615)]
]

# Helper function: check if a point (x,y) is inside a polygon (ray casting)
def point_in_polygon(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        # check if the edge crosses the horizontal line at y
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside

# 6. Prepare storage for results
results = {
    'trial': [],
    'dwell_time_in_aoi_s': [],
    'total_screen_time_s': [],
    'dwell_ratio': [],
    'first_fixation_latency_s': [],
    'fixation_count_in_aoi': [],
    'data_loss_percent': []
}

# 7. Process each trial
for i in range(n_trials):
    trial = df.loc[starts[i]:ends[i]].copy()
    if trial.empty:
        results['trial'].append(i+1)
        for key in results:
            if key != 'trial':
                results[key].append(np.nan)
        continue

    # Trial time (seconds, starting from 0)
    t0 = trial['time_sec'].iloc[0]
    trial['trial_time'] = trial['time_sec'] - t0
    trial_duration = trial['trial_time'].iloc[-1]

    # Data loss: percentage of samples with invalid gaze (binocular average)
    left_ok = trial['left_eye_valid'] == 1
    right_ok = trial['right_eye_valid'] == 1
    valid_samples = left_ok | right_ok
    loss_pct = 100 * (1 - valid_samples.sum() / len(trial))
    results['data_loss_percent'].append(loss_pct)

    # Time interval between consecutive samples
    trial['dt'] = trial['trial_time'].diff().fillna(0)

    # Dwell times: accumulate when gaze is inside AOI
    aoi_time = 0.0
    screen_time = 0.0

    for idx, row in trial.iterrows():
        # Get binocular average if possible, else use one eye
        lx, ly = row['left_eye_gaze_position_x'], row['left_eye_gaze_position_y']
        rx, ry = row['right_eye_gaze_position_x'], row['right_eye_gaze_position_y']
        if pd.notna(lx) and pd.notna(ly) and pd.notna(rx) and pd.notna(ry):
            gx = (lx + rx) / 2
            gy = (ly + ry) / 2
            valid = True
        elif pd.notna(lx) and pd.notna(ly):
            gx, gy = lx, ly
            valid = True
        elif pd.notna(rx) and pd.notna(ry):
            gx, gy = rx, ry
            valid = True
        else:
            valid = False

        dt = row['dt']
        if valid:
            # Always on screen (full screen is the whole display)
            screen_time += dt
            # Check if inside this trial's AOI
            if point_in_polygon(gx, gy, aoi_coords[i]):
                aoi_time += dt

    dwell_ratio = aoi_time / screen_time if screen_time > 0 else 0
    results['dwell_time_in_aoi_s'].append(aoi_time)
    results['total_screen_time_s'].append(screen_time)
    results['dwell_ratio'].append(dwell_ratio)

    # ---- Fixation‑based metrics ----
    # Time window in seconds (original data time, not trial‑relative)
    t_start = trial['time_sec'].iloc[0]
    t_end   = trial['time_sec'].iloc[-1]

    # Fixations that fall inside this trial
    f = fixations[(fixations['onset'] >= t_start) & (fixations['offset'] <= t_end)]

    # Fixations inside AOI
    fix_in_aoi = []
    for _, fix in f.iterrows():
        # Fixation center (average of start and end)
        cx = (fix['start_x'] + fix['end_x']) / 2
        cy = (fix['start_y'] + fix['end_y']) / 2
        if point_in_polygon(cx, cy, aoi_coords[i]):
            fix_in_aoi.append(fix)

    # First fixation latency (time from trial onset to first AOI fixation)
    first_lat = np.nan
    if fix_in_aoi:
        first_lat = fix_in_aoi[0]['onset'] - t_start   # seconds

    results['first_fixation_latency_s'].append(first_lat)
    results['fixation_count_in_aoi'].append(len(fix_in_aoi))

    results['trial'].append(i+1)

# 8. Compute summary statistics (mean ± std)
def mean_std(arr):
    arr_clean = [x for x in arr if pd.notna(x)]
    if len(arr_clean) == 0:
        return np.nan, np.nan
    return np.mean(arr_clean), np.std(arr_clean)

dwell_ratio_mean, dwell_ratio_std = mean_std(results['dwell_ratio'])
first_lat_mean, first_lat_std = mean_std(results['first_fixation_latency_s'])
fix_count_mean, fix_count_std = mean_std(results['fixation_count_in_aoi'])
loss_mean, loss_std = mean_std(results['data_loss_percent'])

summary = {
    'n_trials': n_trials,
    'mean_dwell_ratio': dwell_ratio_mean,
    'std_dwell_ratio': dwell_ratio_std,
    'mean_first_fixation_latency_s': first_lat_mean,
    'std_first_fixation_latency_s': first_lat_std,
    'mean_fixation_count_in_aoi': fix_count_mean,
    'std_fixation_count_in_aoi': fix_count_std,
    'mean_data_loss_percent': loss_mean,
    'std_data_loss_percent': loss_std,
    # Per‑trial lists
    'trial_numbers': results['trial'],
    'dwell_ratio_per_trial': results['dwell_ratio'],
    'first_fixation_latency_per_trial': results['first_fixation_latency_s'],
    'fixation_count_per_trial': results['fixation_count_in_aoi'],
    'dwell_time_aoi_per_trial_s': results['dwell_time_in_aoi_s'],
    'total_screen_time_per_trial_s': results['total_screen_time_s'],
    'data_loss_per_trial': results['data_loss_percent']
}

# 9. Save JSON output
script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(script_dir, 'results')
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, f'{data_file[:-4]}_analysis.json')
with open(out_file, 'w') as f:
    json.dump(summary, f, indent=2)

# 10. Clean up temporary event files
shutil.rmtree(temp_dir)