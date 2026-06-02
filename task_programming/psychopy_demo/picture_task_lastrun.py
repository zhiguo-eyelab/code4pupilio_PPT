#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2025.2.2),
    on 五月 29, 2026, at 10:09
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (
    NOT_STARTED, STARTED, PLAYING, PAUSED, STOPPED, STOPPING, FINISHED, PRESSED, 
    RELEASED, FOREVER, priority
)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2025.2.2'
expName = 'picture_task'  # from the Builder filename that created this script
expVersion = ''
# a list of functions to run when the experiment ends (starts off blank)
runAtExit = []
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'expVersion|hid': expVersion,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = [1920, 1080]
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # replace default participant ID
    if prefs.piloting['replaceParticipantID']:
        expInfo['participant'] = 'pilot'

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version=expVersion,
        extraInfo=expInfo, runtimeInfo=None,
        originPath='C:\\Users\\DeepGaze\\Desktop\\ET_workshop\\psychopy_demo\\picture_task_lastrun.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowGUI=False, allowStencil=False,
            monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='pix',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'pix'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.hideMessage()
    if PILOTING:
        # show a visual indicator if we're in piloting mode
        if prefs.piloting['showPilotingIndicator']:
            win.showPilotingIndicator()
        # always show the mouse in piloting mode
        if prefs.piloting['forceMouseVisible']:
            win.mouseVisible = True
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    
    # Setup iohub keyboard
    ioConfig['Keyboard'] = dict(use_keymap='psychopy')
    
    # Setup iohub experiment
    ioConfig['Experiment'] = dict(filename=thisExp.dataFileName)
    
    # Start ioHub server
    ioServer = io.launchHubServer(window=win, **ioConfig)
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='iohub'
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    currentRoutine : psychopy.data.Routine
        Current Routine we are in at time of pausing, if any. This object tells PsychoPy what Components to pause/play/dispatch.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='ioHub',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # dispatch messages on response components
        if currentRoutine is not None:
            for comp in currentRoutine.getDispatchComponents():
                comp.device.dispatchMessages()
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # update experiment info
    expInfo['date'] = data.getDateStr()
    expInfo['expName'] = expName
    expInfo['expVersion'] = expVersion
    expInfo['psychopyVersion'] = psychopyVersion
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ioHub'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    # --- Initialize components for Routine "task_instruction" ---
    text_pix = visual.TextStim(win=win, name='text_pix',
        text='Picture Viewing Task\n\nThis task shows how to calibrate the tracker, set up gaze triggers, and to access real time sample data to drive a gaze cursor.\n\nPress Enter to calibrate the tracker when you see your face image on screen.\n\nFollowing tracker calibration, look at the cross at screen center to start a trial, until you complete all the tasks.\n\nPress ENTER to START the task.',
        font='Arial',
        pos=(0, 0), draggable=False, height=40.0, wrapWidth=960.0, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_resp_2 = keyboard.Keyboard(deviceName='defaultKeyboard')
    # Run 'Begin Experiment' code from code
    # Code components should usually appear at the top
    # of the routine. This one has to appear after the
    # text component it refers to.
    text_pix.alignText= 'left'
    
    
    # --- Initialize components for Routine "prep_pup" ---
    from pupilio import Pupilio, DefaultConfig
    _pupilio_initialized = False
    TrackerSetup = type('TrackerSetup', (), {'status': NOT_STARTED})()
    
    # --- Initialize components for Routine "calibration" ---
    Calibration = type('Calibration', (), {'status': NOT_STARTED})()
    from datetime import datetime
    
    # --- Initialize components for Routine "start_sampling" ---
    from psychopy import core
    StartSampling = type('StartSampling', (), {'status': NOT_STARTED})()
    StartSampling._sampling_started = False
    
    # --- Initialize components for Routine "fixation_trigger" ---
    polygon_2 = visual.ShapeStim(
        win=win, name='polygon_2', vertices='cross',
        size=(200, 200),
        ori=0.0, pos=(0,0), draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor='white', fillColor='white',
        opacity=None, depth=0.0, interpolate=True)
    text_4 = visual.TextStim(win=win, name='text_4',
        text='Look at the cross to start a new trial',
        font='Arial',
        units='pix', pos=(0, 200), draggable=False, height=30.0, wrapWidth=600.0, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    GazeTrigger = type('GazeTrigger', (), {'status': NOT_STARTED})()
    sample_2 = type('sample_2', (), {'status': NOT_STARTED})()
    gaze_cursor = visual.ShapeStim(
        win=win, name='gaze_cursor',
        size=(60, 60), vertices='circle',
        ori=0.0, pos=[0,0], draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor=(-1.0000, -0.2157, -1.0000), fillColor=(-1.0000, -0.2157, -1.0000),
        opacity=None, depth=-4.0, interpolate=True)
    
    # --- Initialize components for Routine "image_view" ---
    SendTrigger = type('SendTrigger', (), {'status': NOT_STARTED})()
    image = visual.ImageStim(
        win=win,
        name='image', units='pix', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1920, 1080),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    sample = type('sample', (), {'status': NOT_STARTED})()
    key_resp = keyboard.Keyboard(deviceName='defaultKeyboard')
    polygon = visual.ShapeStim(
        win=win, name='polygon',
        size=(60, 60), vertices='circle',
        ori=0.0, pos=[0,0], draggable=False, anchor='center',
        lineWidth=1.0,
        colorSpace='rgb', lineColor=(-1.0000, -0.2157, -1.0000), fillColor=(-1.0000, -0.2157, -1.0000),
        opacity=None, depth=-4.0, interpolate=True)
    
    # --- Initialize components for Routine "stop_sampling" ---
    text_3 = visual.TextStim(win=win, name='text_3',
        text='stop sampling',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    StopSampling = type('StopSampling', (), {'status': NOT_STARTED})()
    StopSampling._stopped = False
    
    # --- Initialize components for Routine "task_end" ---
    text_end = visual.TextStim(win=win, name='text_end',
        text='You have completed the task.\n\nPress Enter to EXIT.',
        font='Arial',
        pos=(0, 0), draggable=False, height=40.0, wrapWidth=960.0, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_instruct = keyboard.Keyboard(deviceName='defaultKeyboard')
    # Run 'Begin Experiment' code from code_2
    # Code components should usually appear at the top
    # of the routine. This one has to appear after the
    # text component it refers to.
    text_end.alignText= 'left'
    
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    if eyetracker is not None:
        eyetracker.enableEventReporting()
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    
    # --- Prepare to start Routine "task_instruction" ---
    # create an object to store info about Routine task_instruction
    task_instruction = data.Routine(
        name='task_instruction',
        components=[text_pix, key_resp_2],
    )
    task_instruction.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_resp_2
    key_resp_2.keys = []
    key_resp_2.rt = []
    _key_resp_2_allKeys = []
    # store start times for task_instruction
    task_instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    task_instruction.tStart = globalClock.getTime(format='float')
    task_instruction.status = STARTED
    thisExp.addData('task_instruction.started', task_instruction.tStart)
    task_instruction.maxDuration = None
    # keep track of which components have finished
    task_instructionComponents = task_instruction.components
    for thisComponent in task_instruction.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "task_instruction" ---
    thisExp.currentRoutine = task_instruction
    task_instruction.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_pix* updates
        
        # if text_pix is starting this frame...
        if text_pix.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_pix.frameNStart = frameN  # exact frame index
            text_pix.tStart = t  # local t and not account for scr refresh
            text_pix.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_pix, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_pix.started')
            # update status
            text_pix.status = STARTED
            text_pix.setAutoDraw(True)
        
        # if text_pix is active this frame...
        if text_pix.status == STARTED:
            # update params
            pass
        
        # *key_resp_2* updates
        waitOnFlip = False
        
        # if key_resp_2 is starting this frame...
        if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_2.frameNStart = frameN  # exact frame index
            key_resp_2.tStart = t  # local t and not account for scr refresh
            key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_2.started')
            # update status
            key_resp_2.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_2.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_2.getKeys(keyList=['return'], ignoreKeys=["escape"], waitRelease=False)
            _key_resp_2_allKeys.extend(theseKeys)
            if len(_key_resp_2_allKeys):
                key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=task_instruction,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            task_instruction.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if task_instruction.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in task_instruction.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "task_instruction" ---
    for thisComponent in task_instruction.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for task_instruction
    task_instruction.tStop = globalClock.getTime(format='float')
    task_instruction.tStopRefresh = tThisFlipGlobal
    thisExp.addData('task_instruction.stopped', task_instruction.tStop)
    # check responses
    if key_resp_2.keys in ['', [], None]:  # No response was made
        key_resp_2.keys = None
    thisExp.addData('key_resp_2.keys',key_resp_2.keys)
    if key_resp_2.keys != None:  # we had a response
        thisExp.addData('key_resp_2.rt', key_resp_2.rt)
        thisExp.addData('key_resp_2.duration', key_resp_2.duration)
    thisExp.nextEntry()
    # the Routine "task_instruction" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # --- Prepare to start Routine "prep_pup" ---
    # create an object to store info about Routine prep_pup
    prep_pup = data.Routine(
        name='prep_pup',
        components=[TrackerSetup],
    )
    prep_pup.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    
    # ---------- Pupilio Initialization (once) ----------
    if not _pupilio_initialized:
        config = DefaultConfig()
        config.simulation_mode = False
        config.cali_mode = 2
        config.instruction_language("en-US")
        config.active_eye = "bino"
        config.face_previewing = True
        config.enable_kappa_verification = False
        config.enable_validation_result_saving = True
        config.enable_debug_logging = False
        config.look_ahead = 2
        config.cali_target_img_maximum_size = 60
        config.cali_target_img_minimum_size = 30
        config.cali_target_animation_frequency = 2
        tracker = Pupilio(config=config)
        tracker._session_created = False
        print("Pupilio tracker initialized with custom settings.")
        _pupilio_initialized = True
    # Mark component as finished and force routine to end
    TrackerSetup.status = FINISHED
    continueRoutine = False
    # store start times for prep_pup
    prep_pup.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    prep_pup.tStart = globalClock.getTime(format='float')
    prep_pup.status = STARTED
    thisExp.addData('prep_pup.started', prep_pup.tStart)
    prep_pup.maxDuration = None
    # keep track of which components have finished
    prep_pupComponents = prep_pup.components
    for thisComponent in prep_pup.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "prep_pup" ---
    thisExp.currentRoutine = prep_pup
    prep_pup.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 1.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=prep_pup,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            prep_pup.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if prep_pup.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in prep_pup.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "prep_pup" ---
    for thisComponent in prep_pup.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for prep_pup
    prep_pup.tStop = globalClock.getTime(format='float')
    prep_pup.tStopRefresh = tThisFlipGlobal
    thisExp.addData('prep_pup.stopped', prep_pup.tStop)
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if prep_pup.maxDurationReached:
        routineTimer.addTime(-prep_pup.maxDuration)
    elif prep_pup.forceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-1.000000)
    thisExp.nextEntry()
    
    # --- Prepare to start Routine "calibration" ---
    # create an object to store info about Routine calibration
    calibration = data.Routine(
        name='calibration',
        components=[Calibration],
    )
    calibration.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    
    # ---------- Pupilio Calibration and Session Creation ----------
    if Calibration.status == NOT_STARTED:
        Calibration.status = STARTED
        # Check tracker exists
        if "tracker" not in locals() and "tracker" not in globals():
            raise NameError("Tracker not found. Please add PupilioInit before Calibration.")
        tracker = tracker
        # Create session (if not already created)
        if not hasattr(tracker, "_session_created") or not tracker._session_created:
            session_name = f"{expName}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            tracker.create_session(session_name)
            tracker._session_created = True
            tracker._session_name = session_name
            print(f"Session created: {session_name}")
        # Run calibration
        print("Starting Pupilio calibration...")
        tracker.calibration_draw(screen=win, validate=False, hands_free=False, bg_color=(245,247,250))
        print("Calibration completed.")
        Calibration.status = FINISHED
        # Force the routine to end immediately
        continueRoutine = False
    # store start times for calibration
    calibration.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    calibration.tStart = globalClock.getTime(format='float')
    calibration.status = STARTED
    thisExp.addData('calibration.started', calibration.tStart)
    calibration.maxDuration = None
    # keep track of which components have finished
    calibrationComponents = calibration.components
    for thisComponent in calibration.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "calibration" ---
    thisExp.currentRoutine = calibration
    calibration.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 30.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=calibration,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            calibration.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if calibration.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in calibration.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "calibration" ---
    for thisComponent in calibration.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for calibration
    calibration.tStop = globalClock.getTime(format='float')
    calibration.tStopRefresh = tThisFlipGlobal
    thisExp.addData('calibration.stopped', calibration.tStop)
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if calibration.maxDurationReached:
        routineTimer.addTime(-calibration.maxDuration)
    elif calibration.forceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-30.000000)
    thisExp.nextEntry()
    
    # --- Prepare to start Routine "start_sampling" ---
    # create an object to store info about Routine start_sampling
    start_sampling = data.Routine(
        name='start_sampling',
        components=[StartSampling],
    )
    start_sampling.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    
    # ---------- Start Sampling (immediate) ----------
    if StartSampling.status == NOT_STARTED:
        StartSampling.status = STARTED
        if "tracker" not in locals() and "tracker" not in globals():
            raise NameError("Tracker not initialized.")
        tracker = tracker
        if hasattr(tracker, "start_sampling"):
            tracker.start_sampling()
            core.wait(0.1)
            print("Pupilio sampling started.")
            StartSampling._sampling_started = True
            StartSampling.status = FINISHED
            # Force the routine to end after this component finishes
            continueRoutine = False
        else:
            print("Warning: tracker object has no start_sampling method.")
    # store start times for start_sampling
    start_sampling.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    start_sampling.tStart = globalClock.getTime(format='float')
    start_sampling.status = STARTED
    thisExp.addData('start_sampling.started', start_sampling.tStart)
    start_sampling.maxDuration = None
    # keep track of which components have finished
    start_samplingComponents = start_sampling.components
    for thisComponent in start_sampling.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "start_sampling" ---
    thisExp.currentRoutine = start_sampling
    start_sampling.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 0.001:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=start_sampling,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            start_sampling.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if start_sampling.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in start_sampling.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "start_sampling" ---
    for thisComponent in start_sampling.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for start_sampling
    start_sampling.tStop = globalClock.getTime(format='float')
    start_sampling.tStopRefresh = tThisFlipGlobal
    thisExp.addData('start_sampling.stopped', start_sampling.tStop)
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if start_sampling.maxDurationReached:
        routineTimer.addTime(-start_sampling.maxDuration)
    elif start_sampling.forceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-0.001000)
    thisExp.nextEntry()
    
    # set up handler to look after randomisation of conditions etc
    trials = data.TrialHandler2(
        name='trials',
        nReps=1.0, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions('img_paths.csv'), 
        seed=None, 
        isTrials=True, 
    )
    thisExp.addLoop(trials)  # add the loop to the experiment
    thisTrial = trials.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
    if thisTrial != None:
        for paramName in thisTrial:
            globals()[paramName] = thisTrial[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisTrial in trials:
        trials.status = STARTED
        if hasattr(thisTrial, 'status'):
            thisTrial.status = STARTED
        currentLoop = trials
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
        if thisTrial != None:
            for paramName in thisTrial:
                globals()[paramName] = thisTrial[paramName]
        
        # --- Prepare to start Routine "fixation_trigger" ---
        # create an object to store info about Routine fixation_trigger
        fixation_trigger = data.Routine(
            name='fixation_trigger',
            components=[polygon_2, text_4, GazeTrigger, sample_2, gaze_cursor],
        )
        fixation_trigger.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # ---------- Gaze Trigger ----------
        GazeTrigger.winX, GazeTrigger.winY = (win.size[0]/2, win.size[1]/2)
        GazeTrigger.winW, GazeTrigger.winH = (100,100)
        GazeTrigger.within = True
        GazeTrigger.minDur = 0.5
        GazeTrigger.inRegion = False
        GazeTrigger.startTime = None
        GazeTrigger.triggered = False
        GazeTrigger.status = NOT_STARTED
        GazeTrigger.periodStart = 0.0
        GazeTrigger.invalidCounter = 0
        GazeTrigger.pausedTime = 0.0
        # ---------- Get Newest Sample ----------
        sample_2.status = NOT_STARTED
        sample_2.startTime = 0
        sample_2.gx = -65535
        sample_2.gy = -65535
        sample_2.ts = -1
        sample_2.latest = (-65535, -65535, -1)
        # store start times for fixation_trigger
        fixation_trigger.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        fixation_trigger.tStart = globalClock.getTime(format='float')
        fixation_trigger.status = STARTED
        thisExp.addData('fixation_trigger.started', fixation_trigger.tStart)
        fixation_trigger.maxDuration = None
        # keep track of which components have finished
        fixation_triggerComponents = fixation_trigger.components
        for thisComponent in fixation_trigger.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "fixation_trigger" ---
        thisExp.currentRoutine = fixation_trigger
        fixation_trigger.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisTrial, 'status') and thisTrial.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *polygon_2* updates
            
            # if polygon_2 is starting this frame...
            if polygon_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                polygon_2.frameNStart = frameN  # exact frame index
                polygon_2.tStart = t  # local t and not account for scr refresh
                polygon_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(polygon_2, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'polygon_2.started')
                # update status
                polygon_2.status = STARTED
                polygon_2.setAutoDraw(True)
            
            # if polygon_2 is active this frame...
            if polygon_2.status == STARTED:
                # update params
                pass
            
            # *text_4* updates
            
            # if text_4 is starting this frame...
            if text_4.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_4.frameNStart = frameN  # exact frame index
                text_4.tStart = t  # local t and not account for scr refresh
                text_4.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_4, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_4.started')
                # update status
                text_4.status = STARTED
                text_4.setAutoDraw(True)
            
            # if text_4 is active this frame...
            if text_4.status == STARTED:
                # update params
                pass
            
            if GazeTrigger.status == NOT_STARTED and t >= 0.0:
                GazeTrigger.status = STARTED
                GazeTrigger.periodStart = t
            if GazeTrigger.status == STARTED and t > GazeTrigger.periodStart + 1e9:
                GazeTrigger.status = FINISHED
            if GazeTrigger.status == STARTED and not GazeTrigger.triggered:
                # Check tracker existence
                if "tracker" not in locals() and "tracker" not in globals():
                    raise NameError("Tracker not initialized.")
                tracker = tracker
                if hasattr(tracker, "estimation_lr"):
                    status, left_eye, right_eye, timestamp, trigger = tracker.estimation_lr()
                    gx_valid = False
                    if status == 0:
                        left_valid = left_eye[13] == 1
                        right_valid = right_eye[13] == 1
                        if left_valid and right_valid:
                            gx = (left_eye[0] + right_eye[0]) / 2
                            gy = (left_eye[1] + right_eye[1]) / 2
                            gx_valid = True
                        elif left_valid:
                            gx, gy = left_eye[0], left_eye[1]
                            gx_valid = True
                        elif right_valid:
                            gx, gy = right_eye[0], right_eye[1]
                            gx_valid = True
                    # Determine if current gaze satisfies the condition (inside/outside)
                    condition = False
                    if gx_valid:
                        inside = (abs(gx - GazeTrigger.winX) < GazeTrigger.winW/2 and
                                 abs(gy - GazeTrigger.winY) < GazeTrigger.winH/2)
                        condition = inside if True else (not inside)
                    # Tolerance and pause/reset logic
                    tol = int(3)
                    pause = True
                    if condition:
                        # Condition satisfied: reset invalid counter
                        GazeTrigger.invalidCounter = 0
                        if not GazeTrigger.inRegion:
                            # Entering region (or re‑entering after pause)
                            GazeTrigger.inRegion = True
                            # If we had paused time (pause mode), adjust startTime to preserve accumulated time
                            if pause and GazeTrigger.pausedTime > 0:
                                GazeTrigger.startTime = t - GazeTrigger.pausedTime
                                GazeTrigger.pausedTime = 0.0
                            else:
                                GazeTrigger.startTime = t
                        else:
                            # Already inside: check if minimum duration reached
                            if t - GazeTrigger.startTime >= GazeTrigger.minDur:
                                GazeTrigger.triggered = True
                                if hasattr(tracker, "set_trigger"):
                                    tracker.set_trigger(999)
                                    print(f"GazeTrigger: sent { 999 }")
                                else:
                                    print("Warning: tracker object has no set_trigger method.")
                    else:
                        # Condition NOT satisfied (invalid gaze or outside region)
                        GazeTrigger.invalidCounter += 1
                        if GazeTrigger.invalidCounter > tol:
                            if pause and GazeTrigger.inRegion:
                                # Pause timer: store elapsed time and move to paused state
                                elapsed = t - GazeTrigger.startTime
                                GazeTrigger.pausedTime = elapsed
                                GazeTrigger.inRegion = False
                                GazeTrigger.startTime = None
                            else:
                                # Hard reset
                                GazeTrigger.inRegion = False
                                GazeTrigger.startTime = None
                                GazeTrigger.pausedTime = 0.0
                else:
                    print("Warning: tracker object has no estimation_lr method.")
                    GazeTrigger.inRegion = False
                    GazeTrigger.startTime = None
            
            # End routine if triggered
            if GazeTrigger.triggered and continueRoutine:
                continueRoutine = False
            
            if sample_2.status == NOT_STARTED and t >= 0.0:
                sample_2.status = STARTED
                sample_2.startTime = t
            if sample_2.status == STARTED and t > sample_2.startTime + 10.0:
                sample_2.status = FINISHED
            if sample_2.status == STARTED:
                if "tracker" not in locals() and "tracker" not in globals():
                    raise NameError("Tracker not initialized.")
                tracker = tracker
                if hasattr(tracker, "estimation_lr"):
                    status, left_eye, right_eye, timestamp, trigger = tracker.estimation_lr()
                    sample_2.ts = timestamp  # always store timestamp
                    if status == 0:
                        left_valid = left_eye[13] == 1
                        right_valid = right_eye[13] == 1
                        if left_valid and right_valid:
                            gx = (left_eye[0] + right_eye[0]) / 2
                            gy = (left_eye[1] + right_eye[1]) / 2
                        elif left_valid:
                            gx, gy = left_eye[0], left_eye[1]
                        elif right_valid:
                            gx, gy = right_eye[0], right_eye[1]
                        else:
                            gx = gy = -65535
                        sample_2.gx = gx
                        sample_2.gy = gy
                        sample_2.latest = (gx, gy, timestamp)
                    else:
                        sample_2.gx = -65535
                        sample_2.gy = -65535
                        sample_2.latest = (-65535, -65535, timestamp)
                else:
                    print("Warning: tracker object has no estimation_lr method.")
                    # Keep existing ts if possible, else sentinel
                    sample_2.latest = (-65535, -65535, sample_2.ts)
            
            # *gaze_cursor* updates
            
            # if gaze_cursor is starting this frame...
            if gaze_cursor.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                gaze_cursor.frameNStart = frameN  # exact frame index
                gaze_cursor.tStart = t  # local t and not account for scr refresh
                gaze_cursor.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(gaze_cursor, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'gaze_cursor.started')
                # update status
                gaze_cursor.status = STARTED
                gaze_cursor.setAutoDraw(True)
            
            # if gaze_cursor is active this frame...
            if gaze_cursor.status == STARTED:
                # update params
                gaze_cursor.setPos((sample_2.gx-win.size[0]/2, win.size[1]/2-sample_2.gy), log=False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=fixation_trigger,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                fixation_trigger.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if fixation_trigger.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in fixation_trigger.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "fixation_trigger" ---
        for thisComponent in fixation_trigger.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for fixation_trigger
        fixation_trigger.tStop = globalClock.getTime(format='float')
        fixation_trigger.tStopRefresh = tThisFlipGlobal
        thisExp.addData('fixation_trigger.stopped', fixation_trigger.tStop)
        # the Routine "fixation_trigger" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "image_view" ---
        # create an object to store info about Routine image_view
        image_view = data.Routine(
            name='image_view',
            components=[SendTrigger, image, sample, key_resp, polygon],
        )
        image_view.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        
        # ---------- Send trigger (synced to screen) ----------
        if SendTrigger.status == NOT_STARTED:
            SendTrigger.status = STARTED
            if "tracker" not in locals() and "tracker" not in globals():
                raise NameError("Tracker not initialized.")
            tracker = tracker
            if hasattr(tracker, "set_trigger"):
                win.callOnFlip(tracker.set_trigger, int(trigger_off))
                print(f"Trigger { trigger_off } sent (synced).")
                SendTrigger.status = FINISHED
            else:
                print("Warning: tracker object has no set_trigger method.")
        image.setImage(image_path)
        # ---------- Get Newest Sample ----------
        sample.status = NOT_STARTED
        sample.startTime = 0
        sample.gx = -65535
        sample.gy = -65535
        sample.ts = -1
        sample.latest = (-65535, -65535, -1)
        # create starting attributes for key_resp
        key_resp.keys = []
        key_resp.rt = []
        _key_resp_allKeys = []
        # store start times for image_view
        image_view.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        image_view.tStart = globalClock.getTime(format='float')
        image_view.status = STARTED
        thisExp.addData('image_view.started', image_view.tStart)
        image_view.maxDuration = None
        # keep track of which components have finished
        image_viewComponents = image_view.components
        for thisComponent in image_view.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "image_view" ---
        thisExp.currentRoutine = image_view
        image_view.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 10.0:
            # if trial has changed, end Routine now
            if hasattr(thisTrial, 'status') and thisTrial.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *image* updates
            
            # if image is starting this frame...
            if image.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                image.frameNStart = frameN  # exact frame index
                image.tStart = t  # local t and not account for scr refresh
                image.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(image, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'image.started')
                # update status
                image.status = STARTED
                image.setAutoDraw(True)
            
            # if image is active this frame...
            if image.status == STARTED:
                # update params
                pass
            
            # if image is stopping this frame...
            if image.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > image.tStartRefresh + 10-frameTolerance:
                    # keep track of stop time/frame for later
                    image.tStop = t  # not accounting for scr refresh
                    image.tStopRefresh = tThisFlipGlobal  # on global time
                    image.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image.stopped')
                    # update status
                    image.status = FINISHED
                    image.setAutoDraw(False)
            
            if sample.status == NOT_STARTED and t >= 0.0:
                sample.status = STARTED
                sample.startTime = t
            if sample.status == STARTED and t > sample.startTime + 10.0:
                sample.status = FINISHED
            if sample.status == STARTED:
                if "tracker" not in locals() and "tracker" not in globals():
                    raise NameError("Tracker not initialized.")
                tracker = tracker
                if hasattr(tracker, "estimation_lr"):
                    status, left_eye, right_eye, timestamp, trigger = tracker.estimation_lr()
                    sample.ts = timestamp  # always store timestamp
                    if status == 0:
                        left_valid = left_eye[13] == 1
                        right_valid = right_eye[13] == 1
                        if left_valid and right_valid:
                            gx = (left_eye[0] + right_eye[0]) / 2
                            gy = (left_eye[1] + right_eye[1]) / 2
                        elif left_valid:
                            gx, gy = left_eye[0], left_eye[1]
                        elif right_valid:
                            gx, gy = right_eye[0], right_eye[1]
                        else:
                            gx = gy = -65535
                        sample.gx = gx
                        sample.gy = gy
                        sample.latest = (gx, gy, timestamp)
                    else:
                        sample.gx = -65535
                        sample.gy = -65535
                        sample.latest = (-65535, -65535, timestamp)
                else:
                    print("Warning: tracker object has no estimation_lr method.")
                    # Keep existing ts if possible, else sentinel
                    sample.latest = (-65535, -65535, sample.ts)
            
            # *key_resp* updates
            waitOnFlip = False
            
            # if key_resp is starting this frame...
            if key_resp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp.frameNStart = frameN  # exact frame index
                key_resp.tStart = t  # local t and not account for scr refresh
                key_resp.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_resp.started')
                # update status
                key_resp.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp.clearEvents, eventType='keyboard')  # clear events on next screen flip
            
            # if key_resp is stopping this frame...
            if key_resp.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > key_resp.tStartRefresh + 10-frameTolerance:
                    # keep track of stop time/frame for later
                    key_resp.tStop = t  # not accounting for scr refresh
                    key_resp.tStopRefresh = tThisFlipGlobal  # on global time
                    key_resp.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp.stopped')
                    # update status
                    key_resp.status = FINISHED
                    key_resp.status = FINISHED
            if key_resp.status == STARTED and not waitOnFlip:
                theseKeys = key_resp.getKeys(keyList=['y','n','left','right','space','enter'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_allKeys.extend(theseKeys)
                if len(_key_resp_allKeys):
                    key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                    key_resp.rt = _key_resp_allKeys[-1].rt
                    key_resp.duration = _key_resp_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # *polygon* updates
            
            # if polygon is starting this frame...
            if polygon.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                polygon.frameNStart = frameN  # exact frame index
                polygon.tStart = t  # local t and not account for scr refresh
                polygon.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(polygon, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'polygon.started')
                # update status
                polygon.status = STARTED
                polygon.setAutoDraw(True)
            
            # if polygon is active this frame...
            if polygon.status == STARTED:
                # update params
                polygon.setPos((sample.gx-win.size[0]/2, win.size[1]/2-sample.gy), log=False)
            
            # if polygon is stopping this frame...
            if polygon.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > polygon.tStartRefresh + 10.0-frameTolerance:
                    # keep track of stop time/frame for later
                    polygon.tStop = t  # not accounting for scr refresh
                    polygon.tStopRefresh = tThisFlipGlobal  # on global time
                    polygon.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'polygon.stopped')
                    # update status
                    polygon.status = FINISHED
                    polygon.setAutoDraw(False)
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=image_view,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                image_view.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if image_view.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in image_view.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "image_view" ---
        for thisComponent in image_view.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for image_view
        image_view.tStop = globalClock.getTime(format='float')
        image_view.tStopRefresh = tThisFlipGlobal
        thisExp.addData('image_view.stopped', image_view.tStop)
        # check responses
        if key_resp.keys in ['', [], None]:  # No response was made
            key_resp.keys = None
        trials.addData('key_resp.keys',key_resp.keys)
        if key_resp.keys != None:  # we had a response
            trials.addData('key_resp.rt', key_resp.rt)
            trials.addData('key_resp.duration', key_resp.duration)
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if image_view.maxDurationReached:
            routineTimer.addTime(-image_view.maxDuration)
        elif image_view.forceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-10.000000)
        # mark thisTrial as finished
        if hasattr(thisTrial, 'status'):
            thisTrial.status = FINISHED
        # if awaiting a pause, pause now
        if trials.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            trials.status = STARTED
        thisExp.nextEntry()
        
    # completed 1.0 repeats of 'trials'
    trials.status = FINISHED
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    # --- Prepare to start Routine "stop_sampling" ---
    # create an object to store info about Routine stop_sampling
    stop_sampling = data.Routine(
        name='stop_sampling',
        components=[text_3, StopSampling],
    )
    stop_sampling.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    
    # ---------- Stop Sampling (immediate) ----------
    if StopSampling.status == NOT_STARTED:
        StopSampling.status = STARTED
        if "tracker" not in locals() and "tracker" not in globals():
            raise NameError("Tracker not initialized.")
        tracker = tracker
        if hasattr(tracker, "stop_sampling"):
            core.wait(0.1)  # allow final samples
            tracker.stop_sampling()
            print("Pupilio sampling stopped.")
            StopSampling._stopped = True
            StopSampling.status = FINISHED
            # Force the routine to end after this component finishes
            continueRoutine = False
        else:
            print("Warning: tracker object has no stop_sampling method.")
    # store start times for stop_sampling
    stop_sampling.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    stop_sampling.tStart = globalClock.getTime(format='float')
    stop_sampling.status = STARTED
    thisExp.addData('stop_sampling.started', stop_sampling.tStart)
    stop_sampling.maxDuration = None
    # keep track of which components have finished
    stop_samplingComponents = stop_sampling.components
    for thisComponent in stop_sampling.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "stop_sampling" ---
    thisExp.currentRoutine = stop_sampling
    stop_sampling.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 3.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_3* updates
        
        # if text_3 is starting this frame...
        if text_3.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_3.frameNStart = frameN  # exact frame index
            text_3.tStart = t  # local t and not account for scr refresh
            text_3.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_3, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'text_3.started')
            # update status
            text_3.status = STARTED
            text_3.setAutoDraw(True)
        
        # if text_3 is active this frame...
        if text_3.status == STARTED:
            # update params
            pass
        
        # if text_3 is stopping this frame...
        if text_3.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > text_3.tStartRefresh + 3-frameTolerance:
                # keep track of stop time/frame for later
                text_3.tStop = t  # not accounting for scr refresh
                text_3.tStopRefresh = tThisFlipGlobal  # on global time
                text_3.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'text_3.stopped')
                # update status
                text_3.status = FINISHED
                text_3.setAutoDraw(False)
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=stop_sampling,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            stop_sampling.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if stop_sampling.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in stop_sampling.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "stop_sampling" ---
    for thisComponent in stop_sampling.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for stop_sampling
    stop_sampling.tStop = globalClock.getTime(format='float')
    stop_sampling.tStopRefresh = tThisFlipGlobal
    thisExp.addData('stop_sampling.stopped', stop_sampling.tStop)
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if stop_sampling.maxDurationReached:
        routineTimer.addTime(-stop_sampling.maxDuration)
    elif stop_sampling.forceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-3.000000)
    thisExp.nextEntry()
    
    # --- Prepare to start Routine "task_end" ---
    # create an object to store info about Routine task_end
    task_end = data.Routine(
        name='task_end',
        components=[text_end, key_instruct],
    )
    task_end.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    # create starting attributes for key_instruct
    key_instruct.keys = []
    key_instruct.rt = []
    _key_instruct_allKeys = []
    # store start times for task_end
    task_end.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    task_end.tStart = globalClock.getTime(format='float')
    task_end.status = STARTED
    thisExp.addData('task_end.started', task_end.tStart)
    task_end.maxDuration = None
    # keep track of which components have finished
    task_endComponents = task_end.components
    for thisComponent in task_end.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "task_end" ---
    thisExp.currentRoutine = task_end
    task_end.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *text_end* updates
        
        # if text_end is starting this frame...
        if text_end.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            text_end.frameNStart = frameN  # exact frame index
            text_end.tStart = t  # local t and not account for scr refresh
            text_end.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(text_end, 'tStartRefresh')  # time at next scr refresh
            # update status
            text_end.status = STARTED
            text_end.setAutoDraw(True)
        
        # if text_end is active this frame...
        if text_end.status == STARTED:
            # update params
            pass
        
        # *key_instruct* updates
        waitOnFlip = False
        
        # if key_instruct is starting this frame...
        if key_instruct.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            key_instruct.frameNStart = frameN  # exact frame index
            key_instruct.tStart = t  # local t and not account for scr refresh
            key_instruct.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_instruct, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_instruct.started')
            # update status
            key_instruct.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_instruct.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_instruct.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_instruct.status == STARTED and not waitOnFlip:
            theseKeys = key_instruct.getKeys(keyList=['return'], ignoreKeys=["escape"], waitRelease=False)
            _key_instruct_allKeys.extend(theseKeys)
            if len(_key_instruct_allKeys):
                key_instruct.keys = _key_instruct_allKeys[0].name  # just the first key pressed
                key_instruct.rt = _key_instruct_allKeys[0].rt
                key_instruct.duration = _key_instruct_allKeys[0].duration
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=task_end,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            task_end.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if task_end.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in task_end.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "task_end" ---
    for thisComponent in task_end.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for task_end
    task_end.tStop = globalClock.getTime(format='float')
    task_end.tStopRefresh = tThisFlipGlobal
    thisExp.addData('task_end.stopped', task_end.tStop)
    # check responses
    if key_instruct.keys in ['', [], None]:  # No response was made
        key_instruct.keys = None
    thisExp.addData('key_instruct.keys',key_instruct.keys)
    if key_instruct.keys != None:  # we had a response
        thisExp.addData('key_instruct.rt', key_instruct.rt)
        thisExp.addData('key_instruct.duration', key_instruct.duration)
    thisExp.nextEntry()
    # the Routine "task_end" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # ---------- Save data and release tracker (experiment end) ----------
    # Ensure dummy object exists (fallback)
    if "TrackerSetup" not in locals() and "TrackerSetup" not in globals():
        TrackerSetup = type('TrackerSetup', (), {'status': NOT_STARTED})()
    if "tracker" in locals() or "tracker" in globals():
        tracker = tracker
        # Determine base file name
        _dataFileName_val = ''
        if _dataFileName_val:
            base_name = _dataFileName_val
        else:
            # Use participant, experiment name, and date (as stored in expInfo)
            base_name = f"{expInfo['participant']}_{expName}_{expInfo['date']}"
        # Add '_pupilio' suffix and '.csv' extension
        base_name = f"{base_name}_pupilio"
        data_folder = ''
        # If data_folder is empty, default to 'data' (same as PsychoPy main data)
        if not data_folder:
            data_folder = 'data'
        os.makedirs(data_folder, exist_ok=True)
        full_path = os.path.join(data_folder, base_name + '.csv')
        try:
            tracker.save_data(full_path)
            print(f"Eye‑tracking data saved to: {os.path.abspath(full_path)}")
        except Exception as e:
            print(f"Error saving eye‑tracking data: {e}")
        # Release tracker
        try:
            tracker.release()
            print("Pupilio tracker released.")
        except Exception as e:
            print(f"Error releasing tracker: {e}")
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # run any 'at exit' functions
    for fcn in runAtExit:
        fcn()
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
