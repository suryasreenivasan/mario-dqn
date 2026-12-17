# Training log: level 1-1

What happened during training, what was changed, and why. All times are local. Training
ran on one laptop CPU (Intel i5-1035G1, 8 GB RAM), plus Google Colab's free T4 GPU from
Dec 11. Every evaluation result is in
[`progress.csv`](progress.csv), plotted in [`progress.png`](progress.png).

"Greedy x" = how far Mario gets with no randomness at all. The flagpole is at x ≈ 3161.

| When | Step | What happened |
|---|---|---|
| Dec 6, 09:00 | 0 | Training starts from scratch. Mario mostly runs right and dies at the first Goomba or pipe. |
| Dec 6 | 50k–450k | Greedy x bounces between about 300 and 600: stuck at the first tall pipes (x≈310) and the first pit (x≈594). Learning only every 8 moves instead of 4 doubled training speed (7 to about 16 steps/s). |
| Dec 6 | 500k–600k | Greedy x climbs to 722, then **899**. The noisy runs average up to 1131. |
| Dec 6, 19:16 | 600k | **Change: checkpoint starts.** Half of training attempts now start partway along the furthest run so far, by replaying its button presses (the emulator is deterministic). Also added: automatic MP4 recording, and stepping the raw emulator (about 13x faster per game step). |
| Dec 6, 19:24 | **612,022** | **First time reaching the flag**, just 12k steps after checkpoint starts. Recorded to `videos/1-1-first-flag.mp4`. |
| Dec 6, 21:41 | 700k | **Change: anti-wall penalty.** Mario was pushing into pipes for up to 8 seconds at a time, because standing still cost almost nothing. Now each stalled move costs a little, and 4 s without progress ends the attempt as a failure. |
| Dec 6–7 | 700k–950k | Greedy x around 435–723. Training attempts reach the flag over a hundred times, but mostly from checkpoint starts. |
| Dec 7 | 1.0M | New best greedy run: **x = 1437**. |
| Dec 7, 06:59 | 1.1M | Added a 5-minute rest every hour so the laptop isn't working flat out nonstop. Greedy x = 1233. |
| Dec 7 | 1.4M | New best greedy run: **x = 1521** (about halfway through the level). Noisy average 1184. |
| Dec 7 | 1.5M | Noisy average reaches **1275**, its best. Greedy x swings: 1521, then 692, then 692. |
| Dec 7, ~18:10 | 1.55M | **Change: learning-rate decay and more practice at the start.** Adam's learning rate drops from 0.00025 to 0.0001 so the network settles instead of swinging. Checkpoint starts go from 50% to 30% of attempts, because the greedy run keeps dying early (x≈600–700), not late. |
| Dec 8–11 | 1.6M–2.75M | Slow, noisy climb on the laptop. New best greedy runs: x = 1409 (1.7M), **2226** (2.15M), 2178 (2.35M). The noisy average reaches 2000 at 2.55M. |
| Dec 11 | 2.75M | **Change: Google Colab GPU training.** Added a CUDA build profile (`mvn -Pcuda`), a Linux launcher and a notebook ([`colab/`](../colab)) that resumes from a published checkpoint and saves to Google Drive every 50k steps. On the GPU the network learns every 2 moves instead of every 8, with a 250k replay memory instead of 100k. |
| Dec 13, ~09:30 | 2.95M | Colab's free GPU quota ran out mid-run and the runtime shut down (about 48k unsaved steps lost). Training moved back to the laptop, starting from the 2.9M save copied off Drive. |
| Dec 13 | 3.05M | New best greedy run: **x = 2386**. |
| Dec 13–15 | 3.1M–4.0M | Greedy x swings between about 300 and 2200 again; the noisy average sits around 1100–2100. The laptop crashed once because its lid was closed, so training now assumes it stays open and plugged in. |
| Dec 15 | 4.05M | New best greedy run: **x = 2732**, about 430 pixels short of the flagpole. |
| Dec 15 | 4.10M | **First clear in a test:** 1 of the 4 slightly random runs reached the flag. |
| Dec 15, ~18:40 | 4.15M | **Change: two separate runs.** The 4.15M save was uploaded to Drive and Colab resumed from it while the laptop also kept training from the same save. The two runs never share saves, so randomness sends them in different directions, and whichever clears first wins. |
| Dec 15–16 | 4.15M–4.30M | Colab run: greedy x = 2226 (4.20M), 2022 (4.25M), 2042 (4.30M). Laptop run: 2467 (4.20M), **2594 with another 1-of-4 noisy clear** (4.25M), 2466 (4.30M). The laptop went to sleep overnight, which paused its run for about 7 hours. |
| Dec 16 | 4.30M | **Change: a second trainer using PPO with parallel games** ([`ppo/`](../ppo), see below). The laptop now runs PPO. The Java DQN pauses at 4.30M, since Colab's free GPU quota ran out again. |
| Dec 17, 03:30 | (PPO 1.09M) | **PPO clears 1-1 with no randomness** (see below). |

## Why Colab's GPU didn't make it faster

Colab ran at about 12 steps/s, the same as the laptop, with the GPU mostly idle (0–30% load).
The Java trainer does one thing at a time: play one move of one game over HTTP, maybe learn,
then play the next move. The network is small, so the GPU finishes its part almost instantly,
and the time goes into the emulator, the HTTP round trip and Java-side data handling. The GPU
did let the network learn 4 times as often per step (every 2 moves instead of 8), so each step
taught it more, but steps per second didn't change.

## PPO with parallel games (Dec 16)

To go faster without paying for hardware, [`ppo/train_ppo.py`](../ppo/train_ppo.py) is a second
trainer, in Python with PyTorch, using PPO (Proximal Policy Optimization), the usual choice for
Mario:

- **Many games at once.** Each game runs in its own process, and one network call picks the
  moves for all of them. Frames pass between processes directly, with no HTTP.
- **Same game setup as the Java trainer:** same emulator code, 7 actions, 4 skipped frames per
  step and 84x84 grayscale frames, so runs and videos are comparable.
- **Practice starts near the trouble spot.** 30% of episodes start between 50% and 95% of the way
  along the furthest run found so far, by replaying its button presses. Since the Java agent
  keeps failing in the last stretch before the flag, this drills that part much more often.
  When PPO's own test run gets further, it switches to practising from its own run.
- **Same goal:** every 20 updates it runs one test with no randomness from the start of the level.
  The first clean clear is recorded to `videos/1-1-ppo-clear.mp4`.

On the laptop with 6 games it starts at about 55 steps/s and settles around 37 steps/s,
about 3 times the Java trainer.

### PPO clears 1-1 (Dec 17)

PPO's own steps, counted from zero. "Best test" = the furthest no-randomness run so far.

| When | PPO step | Best test |
|---|---|---|
| Dec 16, 18:36 | 0 | PPO starts on the laptop, 6 games at once. |
| Dec 16 | 15k–430k | x = 314, then 681, then 722. The early tests die at the first pipes or the first pit, while practice starts already reach the flag hundreds of times. |
| Dec 16–17 | 584k–783k | Fast climb: x = 1516, 1799, 2130, 2228, 2402, 2473. |
| Dec 17 | 1,013,760 | x = **3154**, 7 pixels short of the flag. |
| **Dec 17, 03:30** | **1,090,560** | **Cleared 1-1 with no randomness.** Recorded to [`videos/1-1-ppo-clear.mp4`](../videos/1-1-ppo-clear.mp4); training stopped by itself. |

That took 1.09 million steps and about 9 hours, against 4.3 million steps and about 10 days for
the Java DQN, which never cleared the level in a test. Three things changed at once, so this
doesn't isolate one cause:
- **More data per hour:** 6 games in parallel, about 3 times the speed.
- **A different algorithm:** PPO's updates are steadier than DQN's swinging Q-values.
- **More practice where it failed:** starts biased to the end of the level, where DQN kept failing.

## Observations

- **Training runs reach the flag long before the greedy run can.** With 2% random moves and checkpoint starts, Mario reaches the flag hundreds of times. The no-randomness run still dies around the first pit about half the time. A single bad decision early on ends the whole run, so the greedy test is much harsher than training.
- **Evaluation is noisy.** One greedy run per evaluation means a tiny change in the network can flip one jump, and the result jumps from 1500 to 700. Look at the trend, not single points.
- **Determinism is a superpower.** Checkpoint starts and exact video replays both rely on the emulator doing exactly the same thing for the same button presses.
- **The classic max-pool trick did nothing.** Max-pooling the last two frames, standard for Atari, was a no-op here. The emulator reuses one screen buffer, so both frames were the same array. It was removed with no change in behaviour.
