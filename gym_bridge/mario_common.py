"""Shared Mario environment code for server.py (training bridge) and watch.py.

Every agent step repeats the chosen action for FRAME_SKIP emulator frames and
returns the last frame as 84x84 grayscale uint8. The Java side stacks 4 of these.

The emulator is deterministic, so replaying the same action list from reset
always reaches the same state. Trainer uses this to start episodes partway
through the level, and to re-record a successful run as an MP4.
"""
import base64
import shutil
import subprocess
import time

import gym_super_mario_bros
import numpy as np
from nes_py.wrappers import JoypadSpace

# Must stay in this order: the Java network's output index == index here.
ACTIONS = [
    ['right'],
    ['right', 'A'],
    ['right', 'B'],
    ['right', 'A', 'B'],
    ['A'],
    ['left'],
    [],
]

FRAME_SKIP = 4
SIZE = 84
_YS = (np.arange(SIZE) * 240 / SIZE).astype(int)
_XS = (np.arange(SIZE) * 256 / SIZE).astype(int)


def env_id(level):
    """'1-1' -> one stage (episode ends on death or flag); 'all' -> full game."""
    if level in (None, '', 'all'):
        return 'SuperMarioBros-v0'
    world, stage = level.split('-')
    return f'SuperMarioBros-{int(world)}-{int(stage)}-v0'


def process_frame(obs):
    gray = obs[:, :, 0] * 0.299 + obs[:, :, 1] * 0.587 + obs[:, :, 2] * 0.114
    return gray[np.ix_(_YS, _XS)].astype(np.uint8)


def encode(frame_bytes):
    return base64.b64encode(frame_bytes).decode('ascii')


class Recorder:
    """Pipes raw NES frames into ffmpeg -> 60 fps MP4, scaled 3x with crisp pixels."""

    def __init__(self, path):
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg is None:
            raise RuntimeError('ffmpeg not found on PATH; cannot record ' + path)
        self.path = path
        self.proc = subprocess.Popen(
            [ffmpeg, '-y', '-loglevel', 'error',
             '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '256x240', '-r', '60', '-i', '-',
             '-vf', 'scale=768:720:flags=neighbor',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', path],
            stdin=subprocess.PIPE)
        self.last = None

    def write(self, obs):
        self.last = np.ascontiguousarray(obs, dtype=np.uint8).tobytes()
        self.proc.stdin.write(self.last)

    def close(self, hold_seconds=1.5):
        if self.last is not None:
            for _ in range(int(60 * hold_seconds)):  # pause on the final frame
                self.proc.stdin.write(self.last)
        self.proc.stdin.close()
        self.proc.wait()
        print('Saved video', self.path, flush=True)


class Runner:
    """One emulator, switchable between levels, with frame skipping."""

    def __init__(self):
        self.env = None
        self.level = None
        self.render = False
        self.recorder = None

    def reset(self, level='1-1', render=False, replay=None, record=None):
        """Reset, optionally replay a list of actions, optionally record to an MP4.
        Returns (frame, done); done is True if the replay itself ended the episode."""
        self.stop_recording()
        if self.env is None or level != self.level:
            if self.env is not None:
                self.env.close()
            self.env = JoypadSpace(gym_super_mario_bros.make(env_id(level)), ACTIONS)
            self.level = level
        self.render = render
        obs = self.env.reset()
        if isinstance(obs, tuple):  # newer gym API returns (obs, info)
            obs = obs[0]
        if record:
            self.recorder = Recorder(record)
            self.recorder.write(obs)
        done = False
        for a in replay or []:
            obs, _, done, _ = self._skip(a)
            if done:
                break
        return process_frame(obs), done

    def step(self, action):
        obs, total_reward, done, info = self._skip(action)
        return process_frame(obs), total_reward, done, {
            'x_pos': int(info.get('x_pos', 0)),
            'score': int(info.get('score', 0)),
            'life': int(info.get('life', 0)),
            'flag_get': bool(info.get('flag_get', False)),
            'world': int(info.get('world', 1)),
            'stage': int(info.get('stage', 1)),
            'time': int(info.get('time', 0)),
        }

    def _skip(self, action):
        # Step the raw emulator: same results as the gym wrapper chain, ~10x faster.
        nes = self.env.unwrapped
        buttons = self.env._action_map[int(action)]
        total_reward, done, info, obs = 0.0, False, {}, None
        for _ in range(FRAME_SKIP):
            result = nes.step(buttons)
            obs, info = result[0], result[-1]
            total_reward += float(result[1])
            done = bool(result[2]) or (len(result) == 5 and bool(result[3]))
            if self.recorder:
                self.recorder.write(obs)
            if self.render:
                nes.render()
                time.sleep(1 / 60)
            if done:
                break
        if done:
            self.stop_recording()
        return obs, total_reward, done, info

    def stop_recording(self):
        if self.recorder:
            self.recorder.close()
            self.recorder = None
