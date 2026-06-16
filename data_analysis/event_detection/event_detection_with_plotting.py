# _*_ coding: utf-8 _*_
import os
import pandas as pd
import matplotlib.pyplot as plt
from pupilio import EventDetection   # 假设这个库可用

# 初始化检测器
ed = EventDetection()

input_dir = 'data'
out_dir = 'output'
os.makedirs(out_dir, exist_ok=True)

# input_file = '744541_picture_task_2026-05-29_10h09.51.970_pupilio.csv'
input_file = ('sample_400Hz.csv')
input_path = os.path.join(input_dir, input_file)

# 1. 运行眼动事件检测 (生成 BLK_, FIX_, SAC_)
ed.detect(input_path, output_dir=out_dir, which_eye='left')

# 2. 读取注视点结果 (FIX_ 文件)
fix_file = os.path.join(out_dir, f'FIX_{input_file}')
fixations = pd.read_csv(fix_file)
print(f"检测到 {len(fixations)} 个注视点")

# 3. 读取原始眼动采样数据
raw_data = pd.read_csv(input_path)
print(f"原始采样点总数: {len(raw_data)}")

# 筛选左眼有效点 (valid == 1)
valid = raw_data['left_eye_valid'] == 1
raw_valid = raw_data[valid].copy().reset_index(drop=True)   # 重置索引，让行号连续
# 但注意：fixations 中的 onset_i / offset_i 是基于原始完整数据的行索引
# 所以不能直接用 reset_index 后的行号，而是要在原始完整数据上画图。
# 因此我们不用 raw_valid，而是保留原始索引，绘图时用布尔索引筛选点。
# 更简单：在完整的 raw_data 上，有效点显示，无效点位置为 NaN 会导致线段断裂。
# 这里为了阴影对齐方便，我们直接用完整的 raw_data 和完整的索引。

# 重新读入，不筛选有效点，但绘图时只连接有效点（通过设置 marker 或使用掩码）
raw_full = raw_data.copy()
# 将无效点的坐标改为 NaN，这样 plot 会自动断开线段
x_col = 'left_eye_gaze_position_x'
y_col = 'left_eye_gaze_position_y'
valid_col = 'left_eye_valid'

raw_full.loc[raw_full[valid_col] != 1, x_col] = float('nan')
raw_full.loc[raw_full[valid_col] != 1, y_col] = float('nan')

# 采样序号作为 x 轴
sample_idx = range(len(raw_full))

# 4. 绘图：X 和 Y 随时间变化，用垂直阴影标记注视期
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# 画 X 轨迹
ax1.plot(sample_idx, raw_full[x_col], 'b-', linewidth=0.8, alpha=0.7, label='Gaze X')
ax1.set_ylabel('Gaze X (pixels)')
ax1.legend(loc='upper right')
ax1.grid(alpha=0.3)

# 画 Y 轨迹
ax2.plot(sample_idx, raw_full[y_col], 'g-', linewidth=0.8, alpha=0.7, label='Gaze Y')
ax2.set_ylabel('Gaze Y (pixels)')
ax2.set_xlabel('Sample index (each row = one timestamp)')
ax2.legend(loc='upper right')
ax2.grid(alpha=0.3)

# 添加垂直阴影：每个注视点对应的采样区间 [onset_i, offset_i]
for idx, fix in fixations.iterrows():
    onset = fix['onset_i']   # 起始索引（基于原始数据行号）
    offset = fix['offset_i'] # 结束索引
    # 在两个子图上都画阴影
    ax1.axvspan(onset, offset, alpha=0.2, color='red', label='Fixation' if idx == 0 else "")
    ax2.axvspan(onset, offset, alpha=0.2, color='red')
    # 可选：在阴影上方标注注视编号
    mid = (onset + offset) / 2
    ax1.annotate(str(idx+1), xy=(mid, ax1.get_ylim()[1]*0.95),
                 ha='center', fontsize=8, color='darkred')

ax1.set_title(f'Gaze X and Y over time with fixation periods\nFile: {input_file}')
plt.tight_layout()

# 保存图片
out_plot = os.path.join(out_dir, f'fixation_trace_{input_file.replace(".csv", ".png")}')
plt.savefig(out_plot, dpi=150)
print(f"图片已保存至: {out_plot}")

plt.show()