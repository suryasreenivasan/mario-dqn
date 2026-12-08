# Training log: level 1-1

What happened during training, what was changed, and why. All times are local; training
ran on one laptop CPU (Intel i5-1035G1, 8 GB RAM). Every evaluation result is in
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

## Observations

- **Training runs reach the flag long before the greedy run can.** With 2% random moves and checkpoint starts, Mario reaches the flag hundreds of times. The no-randomness run still dies around the first pit about half the time. A single bad decision early on ends the whole run, so the greedy test is much harsher than training.
- **Evaluation is noisy.** One greedy run per evaluation means a tiny change in the network can flip one jump, and the result jumps from 1500 to 700. Look at the trend, not single points.
- **Determinism is a superpower.** Checkpoint starts and exact video replays both rely on the emulator doing exactly the same thing for the same button presses.
- **The classic max-pool trick did nothing.** Max-pooling the last two frames, standard for Atari, was a no-op here. The emulator reuses one screen buffer, so both frames were the same array. It was removed with no change in behaviour.
