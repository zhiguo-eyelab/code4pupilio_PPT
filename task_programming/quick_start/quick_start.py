# _*_ coding: utf-8 _*_
# Copyright (c) 2024, Hangzhou Deep Gaze Sci & Tech Ltd
# All Rights Reserved

# DESCRIPTION:
# This script shows the most basic commands needed for an eye-tracking task

# load libraries
import pygame
from pygame.locals import FULLSCREEN, HWSURFACE
from pupilio import Pupilio

# initialize PyGame
pygame.init()

# scree size
scn_width, scn_height = (1920, 1080)

# open a window in fullscreen mode
win = pygame.display.set_mode((scn_width, scn_height), FULLSCREEN|HWSURFACE)

# Initialize the tracker
pupil_io = Pupilio()

# create a task session, and set a session name
# If the session name contains spaces,
# it is recommended to replace them with underscores '_'.
pupil_io.create_session(session_name="quick_start")

# calibration and validation (recommended)
# set 'validate' to True if we would like to verify the calibration results
pupil_io.calibration_draw(validate=True, screen=win)

# start recording
pupil_io.start_sampling()

# Recording data for 5 seconds
msg = 'Recording... Script will terminate in 5 seconds.'
font = pygame.font.SysFont('Arial', 32)
_w, _h = font.size(msg)
txt = font.render(msg, True, (255,255,255))
win.fill((128,128,128))
win.blit(txt, ((scn_width - _w)//2, (scn_height - _h)//2))
pygame.display.flip()

pygame.time.wait(5 * 1000)

# stop recording
pupil_io.stop_sampling()

# sleep for 100 ms to capture ending samples
pygame.time.wait(100)

# save sample data to file
pupil_io.save_data("quick_start.csv")

# release the tracker
pupil_io.release()

# quit pygame
pygame.quit()
