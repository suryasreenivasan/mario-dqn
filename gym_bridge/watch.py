"""Watch the trained agent play, using Java's ActionServer (port 6000) for actions.

Run ActionServer in Eclipse first, then:
    venv\\Scripts\\python watch.py          # whole game, switches model per level
    venv\\Scripts\\python watch.py 1-1      # a single level
(Or skip this file and run Evaluator in Eclipse with server.py running.)
"""
import sys
from collections import deque

import requests

from mario_common import Runner, encode

level = sys.argv[1] if len(sys.argv) > 1 else 'all'
runner = Runner()
print("Starting watch mode on", level)

for episode in range(10):
    frame, _ = runner.reset(level, render=True)
    stack = deque([frame] * 4, maxlen=4)
    current = '1-1' if level == 'all' else level
    total_reward, steps, done, info = 0.0, 0, False, {}
    max_x, since_progress = 0, 0

    while not done:
        obs = encode(b''.join(f.tobytes() for f in stack))
        try:
            action = requests.post('http://localhost:6000/action',
                                   json={'obs': obs, 'level': current}, timeout=10).json()['action']
        except Exception as e:
            print(f"Java connection error (is ActionServer running?): {e}")
            action = 0
        frame, reward, done, info = runner.step(action)
        stack.append(frame)
        total_reward += reward
        steps += 1
        if info['flag_get']:
            print(f"  cleared {current}!")
        if level == 'all':
            now = f"{info['world']}-{info['stage']}"
            if now != current:
                max_x, since_progress = 0, 0
            current = now
        if info['x_pos'] > max_x:
            max_x, since_progress = info['x_pos'], 0
        else:
            since_progress += 1
            if since_progress >= 75:  # ~5s stuck against a wall: give up on this try
                print(f"  stuck at x={info['x_pos']}, restarting")
                break

    print(f"Episode {episode} | Steps {steps} | Reward {total_reward:.1f} | "
          f"Reached {info.get('world')}-{info.get('stage')} x={info.get('x_pos')}")
