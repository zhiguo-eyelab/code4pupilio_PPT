import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def read_and_plot_saccades(csv_file_path):
    """
    Read saccade data from CSV file and plot main sequence relationships.

    Parameters:
    -----------
    csv_file_path : str
        Path to the CSV file containing saccade data
    """

    # Read the CSV file
    print(f"Reading file: {csv_file_path}")
    df = pd.read_csv(csv_file_path)

    # Print basic information
    print(f"\nLoaded {len(df)} saccades")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nBasic statistics:")
    print(df[['sac_amp', 'peakv', 'duration']].describe())

    # Filter out any invalid values (NaN, Inf, or zero/negative values)
    df_clean = df.copy()
    df_clean = df_clean[df_clean['sac_amp'] > 0]
    df_clean = df_clean[df_clean['peakv'] > 0]
    df_clean = df_clean[df_clean['duration'] > 0]
    df_clean = df_clean.dropna(subset=['sac_amp', 'peakv', 'duration'])

    print(f"\nAfter cleaning: {len(df_clean)} valid saccades")

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Saccade Main Sequence', fontsize=16, fontweight='bold')

    # Plot 1: Peak Velocity vs Amplitude
    ax1 = axes[0]
    ax1.scatter(df_clean['sac_amp'], df_clean['peakv'],
                alpha=0.6, s=20, c='blue', edgecolors='none')
    ax1.set_xlabel('Saccade Amplitude (degrees)', fontsize=12)
    ax1.set_ylabel('Peak Velocity (deg/s)', fontsize=12)
    ax1.set_title('Peak Velocity vs Amplitude', fontsize=12)
    ax1.grid(True, alpha=0.3)

    # Add trend line (linear regression)
    if len(df_clean) > 1:
        z = np.polyfit(df_clean['sac_amp'], df_clean['peakv'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df_clean['sac_amp'].min(), df_clean['sac_amp'].max(), 100)
        ax1.plot(x_line, p(x_line), 'r-', linewidth=2,
                 label=f'y={z[0]:.2f}x+{z[1]:.1f}')
        ax1.legend(fontsize=10)

    # Plot 2: Duration vs Amplitude
    ax2 = axes[1]
    ax2.scatter(df_clean['sac_amp'], df_clean['duration'],
                alpha=0.6, s=20, c='green', edgecolors='none')
    ax2.set_xlabel('Saccade Amplitude (degrees)', fontsize=12)
    ax2.set_ylabel('Duration (ms)', fontsize=12)
    ax2.set_title('Duration vs Amplitude', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # Add trend line
    if len(df_clean) > 1:
        z2 = np.polyfit(df_clean['sac_amp'], df_clean['duration'], 1)
        p2 = np.poly1d(z2)
        x_line2 = np.linspace(df_clean['sac_amp'].min(), df_clean['sac_amp'].max(), 100)
        ax2.plot(x_line2, p2(x_line2), 'r-', linewidth=2,
                 label=f'y={z2[0]:.2f}x+{z2[1]:.1f}')
        ax2.legend(fontsize=10)

    plt.tight_layout()

    # Save figure
    output_dir = './figures'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    fig_path = os.path.join(output_dir, 'main_sequence.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to: {fig_path}")

    plt.show()

    return df_clean


def plot_by_eye(df, save_fig=True):
    """
    Plot main sequence separately for left and right eyes.
    """
    if 'eye' not in df.columns:
        print("No 'eye' column found. Skipping per-eye analysis.")
        return

    # Clean data
    df_clean = df[df['sac_amp'] > 0].copy()
    df_clean = df_clean.dropna(subset=['sac_amp', 'peakv', 'duration', 'eye'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Main Sequence by Eye', fontsize=16, fontweight='bold')

    # Separate by eye
    left_eye = df_clean[df_clean['eye'] == 'left']
    right_eye = df_clean[df_clean['eye'] == 'right']

    # Plot 1: Peak Velocity vs Amplitude by eye
    ax1 = axes[0]
    if len(left_eye) > 0:
        ax1.scatter(left_eye['sac_amp'], left_eye['peakv'],
                    alpha=0.6, s=20, c='blue', label='Left eye')
    if len(right_eye) > 0:
        ax1.scatter(right_eye['sac_amp'], right_eye['peakv'],
                    alpha=0.6, s=20, c='red', label='Right eye')
    ax1.set_xlabel('Saccade Amplitude (degrees)', fontsize=12)
    ax1.set_ylabel('Peak Velocity (deg/s)', fontsize=12)
    ax1.set_title('Peak Velocity vs Amplitude', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Duration vs Amplitude by eye
    ax2 = axes[1]
    if len(left_eye) > 0:
        ax2.scatter(left_eye['sac_amp'], left_eye['duration'],
                    alpha=0.6, s=20, c='blue', label='Left eye')
    if len(right_eye) > 0:
        ax2.scatter(right_eye['sac_amp'], right_eye['duration'],
                    alpha=0.6, s=20, c='red', label='Right eye')
    ax2.set_xlabel('Saccade Amplitude (degrees)', fontsize=12)
    ax2.set_ylabel('Duration (ms)', fontsize=12)
    ax2.set_title('Duration vs Amplitude', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_fig:
        output_dir = './figures'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        fig_path = os.path.join(output_dir, 'main_sequence_by_eye.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"\nPer-eye figure saved to: {fig_path}")

    plt.show()


# Main execution
if __name__ == "__main__":
    # Specify the path to your CSV file
    # Option 1: If the file is in the current directory
    csv_file = 'output/SAC_sample_400Hz.csv'  # Change this to your actual filename

    # Option 2: If the file is in a subdirectory
    # csv_file = './data/saccades.csv'

    # Check if file exists
    if not os.path.exists(csv_file):
        print(f"File not found: {csv_file}")
        print("Please update the file path to point to your CSV file.")
    else:
        # Read data and create main sequence plots
        df_clean = read_and_plot_saccades(csv_file)

        # Optional: Create per-eye plots
        plot_by_eye(df_clean)

        # Print summary statistics
        print("\nSummary Statistics:")
        print("-" * 50)
        print(f"Total saccades: {len(df_clean)}")
        print(f"Amplitude range: {df_clean['sac_amp'].min():.2f}° - {df_clean['sac_amp'].max():.2f}°")
        print(f"Mean amplitude: {df_clean['sac_amp'].mean():.2f}° ± {df_clean['sac_amp'].std():.2f}°")
        print(f"Mean peak velocity: {df_clean['peakv'].mean():.1f}°/s ± {df_clean['peakv'].std():.1f}°/s")
        print(f"Mean duration: {df_clean['duration'].mean():.1f}ms ± {df_clean['duration'].std():.1f}ms")