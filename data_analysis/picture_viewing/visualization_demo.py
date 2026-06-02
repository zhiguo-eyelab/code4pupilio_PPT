#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Visualization demo for picture viewing task (2 images)
# Uses built‑in EventDetection from pupilio
# Produces a 3‑panel figure: heatmap (from fixations), saccade directions, scanpath

import os
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from scipy.ndimage import gaussian_filter
from scipy.stats import circmean, circvar
from pupilio import EventDetection

# Make plots look nice
mplstyle.use(['fast'])
plt.rcParams['font.family'] = 'serif'

# -------------------------------------------------------------
# CONFIGURATION – students change these two lines
data_folder = 'data'                # folder with CSV file
data_file   = 'picture_viewing.csv' # CSV file name
# -------------------------------------------------------------

# 1. Load gaze data
df = pd.read_csv(os.path.join(data_folder, data_file))
df['time_ms'] = df['timestamp'] / 1_000_000

# 2. Create a temporary folder for event files (overwrites each run)
temp_dir = os.path.join(data_folder, 'temp_events')
if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)
os.makedirs(temp_dir)

# 3. Run event detection (fixations, saccades, blinks)
ed = EventDetection()
ed.detect(os.path.join(data_folder, data_file), output_dir=temp_dir, which_eye='left')

# 4. Load detected events
fixations = pd.read_csv(os.path.join(temp_dir, f'FIX_{data_file}'))
saccades  = pd.read_csv(os.path.join(temp_dir, f'SAC_{data_file}'))

# 5. Find trial boundaries using triggers (onsets 101,102; offsets 201,202)
starts = df[df['trigger'].isin([101, 102])].index
ends   = df[df['trigger'].isin([201, 202])].index
n_trials = min(len(starts), len(ends))

# 6. Collect fixation centers for heatmap (all trials)
fix_centers_x = []
fix_centers_y = []

# 7. Collect saccade directions (radians) for polar plot (all trials)
sac_angles = []

# 8. Store fixations of the first trial for scanpath
fixations_first_trial = None

# 9. Process each trial
for i in range(n_trials):
    trial_df = df.loc[starts[i]:ends[i]].copy()
    if trial_df.empty:
        continue

    # Time window for this trial
    t0 = trial_df['time_ms'].iloc[0]
    t1 = trial_df['time_ms'].iloc[-1]

    # Fixations inside this trial
    f = fixations[(fixations['onset'] >= t0) & (fixations['offset'] <= t1)]

    # Collect fixation centers for heatmap (from all trials)
    for _, fix in f.iterrows():
        center_x = (fix['start_x'] + fix['end_x']) / 2
        center_y = (fix['start_y'] + fix['end_y']) / 2
        fix_centers_x.append(center_x)
        fix_centers_y.append(center_y)

    # Save first trial's fixations for scanpath
    if i == 0:
        fixations_first_trial = f.copy()

    # Saccades inside this trial + directions
    s = saccades[(saccades['onset'] >= t0) & (saccades['offset'] <= t1)]
    for _, sac in s.iterrows():
        dx = sac['end_x'] - sac['start_x']
        dy = sac['end_y'] - sac['start_y']
        angle = np.arctan2(-dy, dx)   # invert y for standard orientation
        sac_angles.append(angle)

# 10. Create the figure (3 panels)
fig = plt.figure(figsize=(14, 4))
ax1 = fig.add_subplot(1, 3, 1)
ax2 = fig.add_subplot(1, 3, 2, projection='polar')
ax3 = fig.add_subplot(1, 3, 3)
fig.subplots_adjust(wspace=0.5)

# ---- Panel A: Fixation density heatmap ----
ax1.set_xlim(0, 1920)
ax1.set_ylim(0, 1080)
ax1.set_xlabel('X (pixels)', fontsize=9)
ax1.set_ylabel('Y (pixels)', fontsize=9)
ax1.set_title('Fixation Density', fontsize=12, fontweight='bold')
ax1.tick_params(axis='both', labelsize=8)

if fix_centers_x:
    bins = 80
    heatmap, xedges, yedges = np.histogram2d(fix_centers_x, fix_centers_y, bins=bins,
                                             range=[[0, 1920], [0, 1080]])
    heatmap_smooth = gaussian_filter(heatmap, sigma=2.0)
    im = ax1.imshow(heatmap_smooth.T, origin='lower', cmap='hot',
                    extent=[0, 1920, 0, 1080], aspect='auto', alpha=0.8)
    plt.colorbar(im, ax=ax1, label='Fixation count', fraction=0.046, pad=0.04)
else:
    ax1.text(0.5, 0.5, 'No fixations found', transform=ax1.transAxes, ha='center')

# ---- Panel B: Saccade direction polar plot ----
if sac_angles:
    angles = np.array(sac_angles)
    angles = np.where(angles < 0, angles + 2 * np.pi, angles)
    bins_polar = np.linspace(0, 2 * np.pi, 37)
    hist, _ = np.histogram(angles, bins=bins_polar)
    mean_dir = circmean(angles)
    theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    max_hist = max(hist)
    ax2.bar(theta, hist, width=2 * np.pi / 36, alpha=0.7,
            color='steelblue', edgecolor='black')
    ax2.plot([mean_dir, mean_dir], [0, max_hist * 1.1], 'r-', lw=2)
    ax2.set_ylim(0, max_hist * 1.25)
    ax2.set_title('Saccade Directions', fontsize=12, fontweight='bold')
    ax2.tick_params(labelsize=7)
else:
    ax2.text(0.5, 0.5, 'No saccades', transform=ax2.transAxes, ha='center')

# ---- Panel C: Scanpath from first trial ----
ax3.set_xlim(0, 1920)
ax3.set_ylim(0, 1080)
ax3.invert_yaxis()
ax3.set_xlabel('X (pixels)', fontsize=9)
ax3.set_ylabel('Y (pixels)', fontsize=9)
ax3.set_title('Scanpath (first image)', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.tick_params(axis='both', labelsize=8)

if fixations_first_trial is not None and len(fixations_first_trial) > 0:
    xs = []
    ys = []
    durations = []
    for _, fix in fixations_first_trial.iterrows():
        xs.append((fix['start_x'] + fix['end_x']) / 2)
        ys.append((fix['start_y'] + fix['end_y']) / 2)
        durations.append(fix['duration'])
    # Connect fixations with lines
    for i in range(len(xs) - 1):
        ax3.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]], 'k-', lw=1, alpha=0.5)
    # Scatter circles sized by duration
    sizes = [d * 5 for d in durations]
    scatter = ax3.scatter(xs, ys, s=sizes, c=range(len(xs)), cmap='viridis',
                          alpha=0.8, edgecolor='black', linewidth=0.5)
    # Add fixation order numbers
    for i, (x, y) in enumerate(zip(xs, ys)):
        ax3.text(x, y, str(i+1), fontsize=8, ha='center', va='center',
                 bbox=dict(boxstyle='circle', facecolor='white', alpha=0.7))
    plt.colorbar(scatter, ax=ax3, label='Fixation order', fraction=0.046, pad=0.04)
else:
    ax3.text(0.5, 0.5, 'No fixations found', transform=ax3.transAxes, ha='center')

plt.tight_layout(pad=1.5)

# 11. Save the figure in a "results" folder at the script's level
script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(script_dir, 'results')
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, f'{data_file[:-4]}_viz.png')
fig.savefig(out_file, dpi=150, bbox_inches='tight')
plt.close()

# 12. Clean up temporary folder
shutil.rmtree(temp_dir)

print(f"Visualization saved to {out_file}")