# _*_ coding: utf-8 _*_
# Copyright (c) 2024, Hangzhou Deep Gaze Sci & Tech Ltd
# All Rights Reserved

# Author: GC Zhu
# Email: zhugc2016@gmail.com

# load libraries
import pygame
from pygame.locals import FULLSCREEN, HWSURFACE
import pupilio

# use a custom config file to control the tracker
config = pupilio.DefaultConfig()

config.face_previewing = 1

config.instruction_language()
config.instruction_language(lang='en-US')
# config.instruction_language(lang='fr-FR')
# config.instruction_language(lang='zh-HK')
# config.instruction_language(lang='es-ES')
# config.instruction_language(lang='jp-JP')
# config.instruction_language(lang='ko-KR')

# initialize PyGame
pygame.init()

# scree size
scn_width, scn_height = (1920, 1080)

# open a window in fullscreen mode
win = pygame.display.set_mode((scn_width, scn_height), FULLSCREEN|HWSURFACE)

# Initialize the tracker
pupil_io = pupilio.Pupilio(config)

# create a task session, and set a session name
# If the session name contains spaces,
# it is recommended to replace them with underscores '_'.
pupil_io.create_session(session_name="quick_start")

# calibration and validation (recommended)
# set 'validate' to True if we would like to verify the calibration results
pupil_io.calibration_draw(validate=True, hands_free=False)

# start retrieving gaze
pupil_io.start_sampling()

# Recording data for 5 seconds
msg = 'Recording... Script will terminate in 5 seconds.'
font = pygame.font.SysFont('Arial', 32)
_w, _h = font.size(msg)
txt = font.render(msg, True, (0,0,0))
win.fill((128,128,128))
win.blit(txt, ((scn_width - _w)//2, (scn_height - _h)//2))
pygame.display.flip()

pygame.time.wait(5 * 1000)

# stop eye tracking sampling
pupil_io.stop_sampling()

# sleep for 100 ms to capture ending samples
pygame.time.wait(100)

# save eye movement data
pupil_io.save_data("eye_movement.csv")

# release the tracker
pupil_io.release()

# quit pygame
pygame.quit()
