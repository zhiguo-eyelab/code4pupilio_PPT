# _*_ coding: utf-8 _*_
# Author: GC Zhu
# Email: zhugc2016@gmail.com
import os
from pupilio import EventDetection
import pandas as pd

# initialize a detector
ed = EventDetection()

input_dir = 'data'
out_dir = 'output'
os.makedirs(out_dir, exist_ok=True)

input_file = '744541_picture_task_2026-05-29_10h09.51.970_pupilio.csv'
ed.detect(os.path.join('data', input_file), output_dir=out_dir, which_eye='left')

# the detector will add keywords BLK, FIX, SAC to the input filename
# e.g., BLK_data_quality_WZG_43_M_1_0.csv, let load one into memory and then take a look
sac = pd.read_csv(os.path.join(out_dir, 'SAC_'+input_file))


