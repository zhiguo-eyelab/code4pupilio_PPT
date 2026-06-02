#!/usr/bin/env python
# Simplified Pupil Reflex Task (flash / background change)
# Fixation cross -> 5s gray baseline -> 1s white OR black flash -> 4s gray recovery
# Alternates flash color each trial (odd trials white, even black). 10 trials total.

import os
import pygame
from pygame.locals import *
from pupilio import Pupilio, DefaultConfig

# ---------- CONFIGURATION ----------
show_gaze = True           # Show green gaze cursor?
n_trials = 10              # Number of flash trials
baseline_duration = 5000   # 5 seconds gray before flash
flash_duration = 1000      # 1 second flash
recovery_duration = 4000   # 4 seconds gray after flash

# Screen dimensions
scn_w, scn_h = 1920, 1080

# ---------- HELPER FUNCTIONS ----------
def draw_cross(color=(0,255,0), size=20, thick=7):
    cx, cy = scn_w//2, scn_h//2
    pygame.draw.line(win, color, (cx-size, cy), (cx+size, cy), thick)
    pygame.draw.line(win, color, (cx, cy-size), (cx, cy+size), thick)

def draw_gaze_cursor():
    left, right, bino = pupil_io.get_current_gaze()
    status, gx, gy = bino
    if status:
        pygame.draw.circle(win, (0,255,0), (int(gx), int(gy)), 50, 5)

# ---------- INIT PYGAME & TRACKER ----------
pygame.init()
win = pygame.display.set_mode((scn_w, scn_h), FULLSCREEN | HWSURFACE)
pygame.mouse.set_visible(False)

config = DefaultConfig()
config.look_ahead = 4
config.active_eye = 0   # binocular
pupil_io = Pupilio(config)

pupil_io.create_session(session_name="pupil_reflex")
pupil_io.calibration_draw(validate=True, hands_free=False, screen=win)
pupil_io.start_sampling()
pygame.time.wait(100)

# ---------- INSTRUCTIONS ----------
def show_instructions():
    win.fill((128,128,128))
    font = pygame.font.Font(None, 48)
    line1 = font.render("Keep looking at the central cross", True, (255,255,255))
    line2 = font.render("The screen will flash white or black", True, (255,255,255))
    line3 = font.render("Press ENTER to start", True, (255,255,255))
    win.blit(line1, (scn_w//2 - line1.get_width()//2, scn_h//2 - 80))
    win.blit(line2, (scn_w//2 - line2.get_width()//2, scn_h//2))
    win.blit(line3, (scn_w//2 - line3.get_width()//2, scn_h//2 + 80))
    pygame.display.flip()
    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type == KEYDOWN and ev.key == K_RETURN:
                waiting = False
        pygame.time.wait(10)

show_instructions()

# ---------- RUN TRIALS ----------
print(f"Starting {n_trials} trials...")
for i in range(1, n_trials + 1):
    print(f"Trial {i}/{n_trials} - Flash: {'WHITE' if i%2==1 else 'BLACK'}")
    
    # ---- Baseline (gray, cross visible) ----
    win.fill((128,128,128))
    draw_cross()
    if show_gaze: draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(i*10 + 1)   # baseline onset
    pygame.time.wait(baseline_duration)
    
    # ---- Flash (white or black, cross still visible) ----
    if i % 2 == 1:
        win.fill((255,255,255))      # white flash
    else:
        win.fill((0,0,0))            # black flash
    draw_cross()
    if show_gaze: draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(i*10 + 2)   # flash onset
    pygame.time.wait(flash_duration)
    
    # ---- Recovery (gray, cross visible) ----
    win.fill((128,128,128))
    draw_cross()
    if show_gaze: draw_gaze_cursor()
    pygame.display.flip()
    pupil_io.set_trigger(i*10 + 3)   # recovery (ITI) onset
    pygame.time.wait(recovery_duration)

# ---------- END & SAVE ----------
win.fill((128,128,128))
pygame.display.flip()
pupil_io.stop_sampling()
data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
data_file = os.path.join(data_dir, "pupil_reflex.csv")
pupil_io.save_data(data_file)
pupil_io.release()
pygame.quit()
print(f"Data saved to {data_file}")