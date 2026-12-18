# Mario DQN: teaching a neural network to play Super Mario Bros. from pixels

A Deep Q-Network written in **Java** (DeepLearning4J) that learns to play Super Mario Bros. by
trial and error. It sees only the screen and is rewarded only for moving right and
reaching the flag. Nobody tells it what a pipe, a Goomba, or a pit is.

**It beat level 1-1.** A second trainer (PPO, 6 games at once) cleared it with no randomness
after about 9 hours on a laptop, where the first one stalled 429 pixels short after 10 days.

[![22-second video: how the AI went from stuck to beating 1-1 (click to play)](videos/mario-explainer.jpg)](videos/mario-explainer.mp4)

*22-second explainer: click the picture to play it.*

![The AI playing, with its view and Q-values on the right](docs/preview.gif)

<!-- YouTube: add your video link here -->

**Videos** (in [`videos/`](videos)):
- [`mario-explainer.mp4`](videos/mario-explainer.mp4): the 22-second explainer above, made with the [/brag](https://github.com/latent-spaces/brag) skill from the project's real footage and results.
- [`1-1-first-flag-explained.mp4`](videos/1-1-first-flag-explained.mp4): the first time it reached the flag, annotated with what the network sees and how it rates every move.
- [`1-1-first-flag.mp4`](videos/1-1-first-flag.mp4): the same run, plain gameplay.
- [`1-1-ppo-clear.mp4`](videos/1-1-ppo-clear.mp4): **the AI clearing 1-1 with no randomness at all** (PPO trainer, step 1,090,560).

## Results so far (level 1-1)

| | |
|---|---|
| Training time | ~10 days, mostly on a laptop CPU (Intel i5-1035G1, 8 GB RAM), plus Google Colab's free GPU |
| Training steps | 4.3 million (1 step = 4 game frames) |
| First time reaching the flag | step **612,022** |
| Best Java DQN test (no randomness) | x = **2732** of 3161 (step 4.05M, about 430 pixels short of the flag) |
| Clears in tests | 1 of the 4 slightly random runs reached the flag at 4.10M and again at 4.25M |
| Flag reached in training | thousands of times since step 612k |
| **Level cleared (no randomness)** | **yes, by the PPO trainer at step 1,090,560**, after about 9 hours on the laptop ([video](videos/1-1-ppo-clear.mp4)) |
| Java DQN | not cleared after 4.3M steps; best x = 2732 |

**DQN vs PPO on the same laptop:**

| | Java DQN | PPO with parallel games |
|---|---|---|
| Steps trained | 4.3 million | **1.09 million** |
| Speed | ~13 steps/s | ~37 steps/s |
| Training time | about 10 days | **about 9 hours** |
| Best test with no randomness | x = 2732 of 3161 | **cleared** |

![Evaluation progress](docs/progress.png)

The evaluation runs are noisy: a small change in the network can flip one jump and end a
run at the first pit instead of halfway. The trend is upward. The full numbers are in
[`docs/progress.csv`](docs/progress.csv), and the story of each change is in
[`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md).

## How it works

```mermaid
flowchart LR
    subgraph Java["Java (DL4J): the brain"]
        T[Trainer<br/>Double DQN] --> R[(Replay buffer<br/>100k moves)]
        R --> T
        T --> N[Conv neural net<br/>84x84x4 to 7 Q-values]
    end
    subgraph Py["Python: the game"]
        B[Flask bridge<br/>server.py] --> E[NES emulator<br/>gym-super-mario-bros]
    end
    T -- "POST /step {action}" --> B
    B -- "84x84 frame, reward, done, x" --> T
```

The neural network lives in Java. The NES emulator only exists as a Python package, so a
small Flask server (`gym_bridge/server.py`) runs the game and the trainer talks to it over
HTTP on localhost.

### What the network sees
- Each screen is shrunk to **84x84 grayscale**.
- It gets the **last 4 frames stacked**, so it can tell which way things are moving.
- Each chosen action is held for **4 frames** (frame skip). That's 15 decisions per second of game time.

### What it can do: 7 button combos
`Right`, `Right + Jump`, `Right + Run`, `Right + Run + Jump`, `Jump`, `Left`, `Do nothing`

### The network
The classic "Nature DQN" layout:
- conv 8x8 / 32 filters / stride 4
- conv 4x4 / 64 / stride 2
- conv 3x3 / 64 / stride 1
- dense 512
- 7 outputs

It uses Adam (learning rate 0.00025, lowered to 0.0001 after 1M steps), MSE loss and gradient clipping. Each output is a **Q-value**: the total future reward the network expects if it presses that button combo now.

### How it learns (Double DQN)
1. **Act:** play using the action with the highest Q-value. With probability epsilon (1.0 decaying to 0.02), press something random instead to explore.
2. **Remember:** store every (screen, action, reward, next screen) in a replay buffer of 100k moves.
3. **Learn:** every 8 moves, sample 32 random memories and nudge the network toward
   `reward + 0.99 * Q_target(next screen, best action by the online net)`.
   A separate **target network** is copied from the main network every 10k steps, which keeps the targets stable.

### Reward
- The game's own reward: moving right is positive, the clock ticking is negative, dying is -15. It's scaled to the range [-1, 1].
- **+1** for reaching the flag.
- **Anti-wall penalty**: after about 1.3 s with no new progress, each move costs a little. After about 4 s stuck, the attempt ends and counts as a failure. The total stays just under the penalty for dying, so the AI never learns that jumping into a pit beats waiting.

### Evaluation
Every 50k steps, the trainer saves a checkpoint and plays:
- 1 run with no randomness ("greedy")
- 4 runs with 5% random moves

The best-scoring model is kept as `models/<level>/best.zip`. The level counts as **solved** when the greedy run clears it and at least 3 of the 4 noisy runs do too.

## Tricks that made a difference

- **Checkpoint starts.** The emulator is deterministic, so replaying the button presses of the furthest run so far lands Mario at exactly the same spot. Some training attempts (50%, now 30%) start partway along that run, mostly near where it died. Mario then practises the hard late sections instead of replaying the easy start every time. This is what got it to the flag for the first time, 12k steps after it was added. Evaluation always starts from the real beginning.
- **Exact replays as video.** Because of the same determinism, any run can be re-recorded exactly from its list of button presses (`models/1-1/best_run.txt` is one digit per move). That's how the MP4s are made without slowing down training.
- **Anti-wall shaping.** Early versions would push into a pipe for 8 seconds at a time, because standing still cost almost nothing. A small stall penalty plus counting long stalls as failures fixed it.
- **Learning-rate decay.** Late in training the greedy run swung between good and bad (1521 then 692). Smaller updates help it settle.
- **Speed on a laptop CPU.** Learning is the slow part (one batch update takes about 0.2 s), so the trainer learns every 8 moves instead of every 4. That took it from 7 to about 16 steps/s. Stepping the raw emulator instead of gym's wrapper chain made game steps about 13x faster with identical results.
- **Memory.** Consecutive states share their frame arrays as raw bytes, so 100k remembered moves take about 0.8 GB instead of several GB.
- **Something that turned out not to matter:** max-pooling the last two frames, a standard Atari trick, was a no-op here. The emulator reuses one screen buffer, so both "frames" were the same object.

## Project layout

```
src/main/java/com/mario/rl/
  Trainer.java          training loop, Double DQN, evaluation, checkpoints, videos
  NetworkBuilder.java   the conv net
  MarioEnvironment.java HTTP client for the Python bridge, frame stacking
  ReplayBuffer.java     experience replay
  Policy.java           model loading, Q-values, greedy actions
  Evaluator.java        watch the trained AI play (opens the game window)
  ActionServer.java     serves actions + Q-values on port 6000 (used by watch.py and explain_video.py)
  Levels.java           per-level model folders, 1-1 to 8-4 curriculum
gym_bridge/
  server.py             Flask bridge around the emulator (port 5000)
  mario_common.py       actions, frame processing, deterministic replay, MP4 recorder
  watch.py              watch the AI via ActionServer
  explain_video.py      renders the annotated "how the AI thinks" video
  plot_progress.py      builds docs/progress.png and docs/progress.csv from the training logs
ppo/
  train_ppo.py          PPO trainer with parallel games and practice starts (Python/PyTorch)
  start_ppo.ps1         start it in the background (log in logs/ppo.log)
  stop_ppo.ps1          stop it
colab/                  Google Colab notebook, Linux launcher, checkpoint packer
models/<level>/         best.zip, latest.zip, progress.properties, best_run.txt, SOLVED
videos/                 recorded runs
docs/                   chart, preview GIF, training log
start_training.ps1      start bridge + trainer in the background (logs in logs/)
stop_training.ps1       stop them
*.launch                Eclipse run configurations
```

## Running it yourself (Windows)

**You need:** JDK 17+, Maven (or Eclipse with m2e), Python 3.10, and
[ffmpeg](https://ffmpeg.org/) on your PATH (for videos).

```powershell
# 1. Python side
cd gym_bridge
py -3.10 -m venv venv
venv\Scripts\pip install -r requirements.txt
cd ..

# 2. Java side
mvn compile

# 3. Train (resumes automatically from models/<level>/latest.zip)
powershell -ExecutionPolicy Bypass -File start_training.ps1 1-1 3000000
#    or, in Eclipse: start gym_bridge\start_bridge.bat, then run "Mario - Train 1-1"
```

`start_training.ps1` reads the trainer's classpath from `target/train-args.txt`
(`-Xmx3g`, `-cp <all jars>;target/classes`, `com.mario.rl.Trainer`). Generate yours
once with `mvn dependency:build-classpath` and paste the result after `-cp`.

**Options**
- **Level:** `1-1`, or `all` (trains 1-1 to 8-4 in order, each level starting from the previous level's model).
- **Rest breaks:** training pauses 5 minutes every hour so the laptop gets a break. Change this with `-Dmario.restEvery=60 -Dmario.rest=5` (minutes; `rest=0` turns breaks off).

**Watch the AI play**
- In Eclipse, run "Mario - Watch 1-1" with the bridge running.
- Or start `ActionServer`, then `gym_bridge\venv\Scripts\python gym_bridge\watch.py 1-1`.

**Make the videos and chart**
```powershell
# with ActionServer running (optionally -Dmario.model=models/1-1/latest.zip)
cd gym_bridge
venv\Scripts\python explain_video.py ..\models\1-1\best_run.txt ..\videos\1-1-explained.mp4 1-1 "subtitle text"
venv\Scripts\python plot_progress.py
```

## Training on Google Colab (free GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suryasreenivasan/mario-dqn/blob/main/colab/mario_dqn_colab.ipynb)

The notebook in `colab/` keeps training on Colab's free T4 GPU instead of your own PC. Open it with the
badge, pick **Runtime → Change runtime type → T4 GPU**, and run the cells. It clones this repo, downloads
the newest save from the [`checkpoint` release](https://github.com/suryasreenivasan/mario-dqn/releases/tag/checkpoint),
builds the trainer with the CUDA backend (`mvn -Pcuda`), and saves progress to your Google Drive every 50k
steps so it can resume after a disconnect. Copy `My Drive/mario-dqn/models/1-1` back into `models/1-1` to
continue on your PC. To publish a newer save: `python colab/make_checkpoint.py`, then
`gh release upload checkpoint colab/checkpoint.zip --clobber`.

## Second trainer: PPO with parallel games (Python)

The Java trainer plays one game at a time, so it manages only about 12 steps/s, even on a GPU.
[`ppo/train_ppo.py`](ppo/train_ppo.py) is a faster alternative in Python/PyTorch. It uses PPO with
several emulators running in parallel processes, the same game setup as the Java trainer, and
**practice starts** that drop 30% of episodes into the last half of the level, where the DQN agent
keeps failing. On the laptop it runs at about 55 steps/s with 6 games. Details are in
[`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md#ppo-with-parallel-games-dec-16).

```powershell
gym_bridge\venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
powershell -ExecutionPolicy Bypass -File ppo\start_ppo.ps1 6   # 6 parallel games, log in logs\ppo.log
powershell -ExecutionPolicy Bypass -File ppo\stop_ppo.ps1
```

It saves to `ppo/models/1-1/` at every test and resumes from there. The first clean clear is
recorded to `videos/1-1-ppo-clear.mp4`.

**Result:** it cleared 1-1 with no randomness at step 1,090,560, about 9 hours after it started,
where the Java DQN hadn't cleared it after 4.3 million steps.

## Credits

- [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros) and [nes-py](https://github.com/Kautenja/nes-py) by Christian Kauten (emulator and environment)
- [DeepLearning4J](https://deeplearning4j.konduit.ai/) (neural networks in Java)
- The DQN and Double DQN papers: Mnih et al. 2015, van Hasselt et al. 2016

Super Mario Bros. is a trademark of Nintendo. This is a non-commercial research and
learning project and does not include any game files. The game environment comes from
the `gym-super-mario-bros` Python package.
