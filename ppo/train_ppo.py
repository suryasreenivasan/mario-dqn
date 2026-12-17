"""PPO trainer for Super Mario Bros 1-1, with many emulators playing at once.

This is a faster alternative to the Java DQN trainer. It uses the same emulator
code (gym_bridge/mario_common.py), the same 7 actions and the same 84x84
grayscale frames, so its runs and videos look like the Java ones.

Why it is faster:
  * N emulators run in parallel worker processes, and one network call picks
    actions for all of them (the Java trainer plays one game at a time).
  * No HTTP: frames go between processes as raw numpy arrays.
  * PPO learns from every step of every game in big batches, which suits a GPU.

Practice starts: some episodes start partway through the level by replaying a
prefix of the furthest run found so far (models/1-1/best_run.txt from the Java
trainer, or ppo/models/1-1/best_run.txt once PPO beats it). The emulator is
deterministic, so this lands on the same spot every time. Starts are biased
towards the end of the level, where the agent keeps failing.

Run (from the project root):
  gym_bridge/venv/Scripts/python ppo/train_ppo.py --envs 8
Stop with Ctrl+C; it resumes from ppo/models/1-1/ppo_latest.pt.
"""
import argparse
import multiprocessing as mp
import os
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')  # old gym prints API deprecation warnings for every emulator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'gym_bridge'))
from mario_common import ACTIONS, Runner  # noqa: E402

NUM_ACTIONS = len(ACTIONS)
STACK = 4
STUCK_LIMIT = 60      # steps with no new max x before the episode ends (like the Java trainer)
STUCK_PENALTY = -0.5
FLAG_BONUS = 2.0


def shape_reward(reward, info):
    """The env reward (x progress, clock, -15 on death) scaled to about [-1, 1], plus a flag bonus."""
    r = max(-1.0, min(1.0, reward / 15.0))
    if info['flag_get']:
        r += FLAG_BONUS
    return r


def load_run(path):
    """best_run.txt: first line is the furthest x, second line one digit per action."""
    try:
        with open(path) as f:
            x = int(f.readline().strip())
            acts = [int(c) for c in f.readline().strip()]
        return x, acts
    except (OSError, ValueError):
        return 0, []


# ---------------------------------------------------------------- worker processes

def worker(conn, level, seed):
    random.seed(seed)
    runner = Runner()
    practice, practice_p, lo, hi = [], 0.0, 0.5, 0.95
    state = {}

    def reset():
        prefix = []
        if practice and random.random() < practice_p:
            k = random.randint(int(len(practice) * lo), int(len(practice) * hi))
            prefix = practice[:k]
        frame, done = runner.reset(level, False, replay=prefix)
        if done:  # the replay itself ended the episode: start from the beginning
            frame, _ = runner.reset(level, False)
            prefix = []
        state.update(max_x=0, since_best=0, start=len(prefix) > 0)
        return frame

    while True:
        cmd, arg = conn.recv()
        if cmd == 'practice':
            practice, practice_p, lo, hi = arg
            conn.send(None)
        elif cmd == 'reset':
            conn.send(reset())
        elif cmd == 'step':
            frame, reward, done, info = runner.step(arg)
            r = shape_reward(reward, info)
            x = info['x_pos']
            if x > state['max_x']:
                state['max_x'], state['since_best'] = x, 0
            else:
                state['since_best'] += 1
            if not done and state['since_best'] >= STUCK_LIMIT:
                done, r = True, r + STUCK_PENALTY
            ep = None
            if done:
                ep = (state['max_x'], info['flag_get'], state['start'])
                frame = reset()
            conn.send((frame, r, done, ep))
        elif cmd == 'close':
            break


class VecEnv:
    def __init__(self, n, level):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, level, 1000 + i), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def set_practice(self, acts, p, lo, hi):
        for c in self.conns:
            c.send(('practice', (acts, p, lo, hi)))
        for c in self.conns:
            c.recv()

    def reset(self):
        for c in self.conns:
            c.send(('reset', None))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(('step', int(a)))
        out = [c.recv() for c in self.conns]
        frames, rewards, dones, eps = zip(*out)
        return np.stack(frames), np.array(rewards, np.float32), np.array(dones), eps

    def close(self):
        for c in self.conns:
            c.send(('close', None))


# ---------------------------------------------------------------- network

class Net(nn.Module):
    """The usual Atari CNN with a policy head and a value head."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(STACK, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU())
        self.pi = nn.Linear(512, NUM_ACTIONS)
        self.v = nn.Linear(512, 1)

    def forward(self, x):
        h = self.conv(x.float() / 255.0)
        return self.pi(h), self.v(h).squeeze(-1)


# ---------------------------------------------------------------- evaluation

def greedy_run(net, device, level, record=None):
    """One deterministic run from the start of the level. Returns (max_x, flag, actions)."""
    runner = Runner()
    frame, _ = runner.reset(level, False, record=record)
    stack = [frame] * STACK
    acts, max_x, since_best = [], 0, 0
    while True:
        obs = torch.from_numpy(np.stack(stack)[None]).to(device)
        with torch.no_grad():
            a = int(net(obs)[0].argmax(1).item())
        frame, _, done, info = runner.step(a)
        acts.append(a)
        stack = stack[1:] + [frame]
        if info['x_pos'] > max_x:
            max_x, since_best = info['x_pos'], 0
        else:
            since_best += 1
        if done or since_best >= STUCK_LIMIT:
            runner.stop_recording()
            runner.env.close()
            return max_x, info['flag_get'], acts


# ---------------------------------------------------------------- training

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level', default='1-1')
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--steps', type=int, default=128, help='steps per env per update')
    ap.add_argument('--total', type=int, default=10_000_000, help='total agent steps (all envs)')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--gamma', type=float, default=0.9)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--minibatch', type=int, default=256)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--entropy', type=float, default=0.01)
    ap.add_argument('--practice', type=float, default=0.3, help='share of episodes that start partway in')
    ap.add_argument('--practice-from', type=float, default=0.5, help='earliest start, as a share of the run')
    ap.add_argument('--eval-every', type=int, default=20, help='updates between greedy tests')
    ap.add_argument('--out', default=os.path.join(ROOT, 'ppo', 'models'))
    ap.add_argument('--videos', default=os.path.join(ROOT, 'videos'))
    ap.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 = default)')
    ap.add_argument('--rest', type=int, default=300,
                    help='seconds to pause every hour so a laptop can cool down (0 = never)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.threads:
        torch.set_num_threads(args.threads)
    out = os.path.join(args.out, args.level)
    os.makedirs(out, exist_ok=True)
    os.makedirs(args.videos, exist_ok=True)
    ckpt_path = os.path.join(out, 'ppo_latest.pt')
    run_path = os.path.join(out, 'best_run.txt')

    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps, updates, best_x = 0, 0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(ck['net'])
        opt.load_state_dict(ck['opt'])
        steps, updates, best_x = ck['steps'], ck['updates'], ck['best_x']
        print(f'Resuming from step {steps} (update {updates}, best test x={best_x})', flush=True)
    print(f'Device {device}, {args.envs} parallel games', flush=True)

    # Practice starts from the furthest run: ours if we have one, else the Java trainer's.
    run_x, run_acts = load_run(run_path)
    java_x, java_acts = load_run(os.path.join(ROOT, 'models', args.level, 'best_run.txt'))
    if java_x > run_x:
        run_x, run_acts = java_x, java_acts
    if run_acts:
        print(f'Practice starts: {args.practice:.0%} of episodes, from the furthest run (x={run_x}, '
              f'{len(run_acts)} actions)', flush=True)

    envs = VecEnv(args.envs, args.level)
    envs.set_practice(run_acts, args.practice, args.practice_from, 0.95)
    obs_frames = envs.reset()
    stacks = np.repeat(obs_frames[:, None], STACK, axis=1)  # (N, 4, 84, 84)

    T, N = args.steps, args.envs
    ep_x, ep_flags, ep_count = [], 0, 0
    t0, s0 = time.time(), steps
    last_rest = time.time()
    try:
        while steps < args.total:
            if args.rest and time.time() - last_rest > 3600:
                print(f'[{args.level}] Resting {args.rest // 60} min so the laptop gets a break', flush=True)
                time.sleep(args.rest)
                last_rest = time.time()
                t0 += args.rest  # keep steps/s about training time only
            # ---- collect T steps from every game
            b_obs = torch.zeros((T, N, STACK, 84, 84), dtype=torch.uint8)
            b_act = torch.zeros((T, N), dtype=torch.long)
            b_logp = torch.zeros((T, N))
            b_val = torch.zeros((T + 1, N))
            b_rew = torch.zeros((T, N))
            b_done = torch.zeros((T, N))
            for t in range(T):
                o = torch.from_numpy(stacks)
                with torch.no_grad():
                    logits, v = net(o.to(device))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                b_obs[t], b_act[t] = o, a.cpu()
                b_logp[t], b_val[t] = dist.log_prob(a).cpu(), v.cpu()
                frames, r, d, eps = envs.step(a.cpu().numpy())
                b_rew[t], b_done[t] = torch.from_numpy(r), torch.from_numpy(d.astype(np.float32))
                stacks = np.concatenate([stacks[:, 1:], frames[:, None]], axis=1)
                for i, e in enumerate(eps):
                    if e is not None:
                        stacks[i] = frames[i]  # new episode: fill the stack with its first frame
                        if not e[2]:           # count only episodes from the real start
                            ep_x.append(e[0])
                        ep_flags += int(e[1])
                        ep_count += 1
            with torch.no_grad():
                b_val[T] = net(torch.from_numpy(stacks).to(device))[1].cpu()
            steps += T * N

            # ---- advantages (GAE)
            adv = torch.zeros((T, N))
            last = torch.zeros(N)
            for t in reversed(range(T)):
                nonterm = 1.0 - b_done[t]
                delta = b_rew[t] + args.gamma * b_val[t + 1] * nonterm - b_val[t]
                last = delta + args.gamma * args.lam * nonterm * last
                adv[t] = last
            ret = adv + b_val[:T]

            # ---- PPO update
            f_obs = b_obs.reshape(T * N, STACK, 84, 84)
            f_act, f_logp = b_act.reshape(-1), b_logp.reshape(-1)
            f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
            for _ in range(args.epochs):
                perm = torch.randperm(T * N)
                for i in range(0, T * N, args.minibatch):
                    idx = perm[i:i + args.minibatch]
                    logits, v = net(f_obs[idx].to(device))
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = torch.exp(dist.log_prob(f_act[idx].to(device)) - f_logp[idx].to(device))
                    A = f_adv[idx].to(device)
                    pg = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
                    vl = F.smooth_l1_loss(v, f_ret[idx].to(device))
                    loss = pg + vl - args.entropy * dist.entropy().mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
            updates += 1

            # ---- log
            dt = time.time() - t0
            mean_x = int(np.mean(ep_x[-50:])) if ep_x else 0
            print(f'[{args.level}] update {updates} | steps {steps} | episodes {ep_count} | '
                  f'flags {ep_flags} | avg x (from start) {mean_x} | '
                  f'{(steps - s0) / dt:.0f} steps/s', flush=True)

            # ---- greedy test, save
            if updates % args.eval_every == 0:
                net.eval()
                x, flag, acts = greedy_run(net, device, args.level)
                net.train()
                print(f'[{args.level}] TEST step {steps} | greedy: {"CLEARED" if flag else "failed"} x={x}',
                      flush=True)
                if x > run_x:  # a new furthest run: practise from it from now on
                    run_x, run_acts = x, acts
                    with open(run_path, 'w') as f:
                        f.write(f'{x}\n' + ''.join(map(str, acts)) + '\n')
                    envs.set_practice(run_acts, args.practice, args.practice_from, 0.95)
                if x > best_x:
                    best_x = x
                    torch.save(net.state_dict(), os.path.join(out, 'ppo_best.pt'))
                if flag:
                    video = os.path.join(args.videos, f'{args.level}-ppo-clear.mp4')
                    print(f'[{args.level}] The AI cleared the level! Recording {video}', flush=True)
                    net.eval()
                    greedy_run(net, device, args.level, record=video)
                    torch.save(net.state_dict(), os.path.join(out, 'ppo_solved.pt'))
                    open(os.path.join(out, 'SOLVED'), 'w').write(f'steps={steps}\n')
                    break
                torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'steps': steps,
                            'updates': updates, 'best_x': best_x}, ckpt_path)
    finally:
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'steps': steps,
                    'updates': updates, 'best_x': best_x}, ckpt_path)
        envs.close()
        print('Saved', ckpt_path, flush=True)


if __name__ == '__main__':
    main()
