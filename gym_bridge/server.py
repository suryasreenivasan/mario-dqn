"""HTTP bridge between the Java trainer and the NES emulator.

Run:  venv\\Scripts\\python server.py
POST /reset {"level": "1-1" | "all", "render": false}
POST /step  {"action": 0..6}
Observations are one 84x84 uint8 frame, base64-encoded.
"""
import logging
import os

from flask import Flask, jsonify, request

from mario_common import Runner, encode

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)  # no log line per request
runner = Runner()


@app.route('/reset', methods=['POST'])
def reset():
    body = request.get_json(silent=True) or {}
    frame, done = runner.reset(body.get('level', '1-1'), bool(body.get('render', False)),
                               replay=body.get('replay'), record=body.get('record'))
    return jsonify({'obs': encode(frame.tobytes()), 'done': done})


@app.route('/step', methods=['POST'])
def step():
    try:
        frame, reward, done, info = runner.step(request.json['action'])
        return jsonify({'obs': encode(frame.tobytes()), 'reward': reward,
                        'done': done, 'info': info})
    except Exception as e:  # emulator in a bad state: end the episode
        print(f"Step error: {e}")
        frame, _ = runner.reset(runner.level, runner.render)
        return jsonify({'obs': encode(frame.tobytes()), 'reward': 0.0, 'done': True,
                        'info': {'x_pos': 0, 'score': 0, 'life': 0, 'flag_get': False,
                                 'world': 1, 'stage': 1, 'time': 0}})


@app.route('/health')
def health():
    return 'ok'


if __name__ == '__main__':
    port = int(os.environ.get('MARIO_PORT', '5000'))
    print(f"Mario Gym Bridge starting on port {port}...")
    # threaded=False: one emulator, so requests must never overlap
    app.run(host='127.0.0.1', port=port, debug=False, threaded=False)
