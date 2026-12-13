package com.mario.rl;
// Start the bridge first:  gym_bridge\venv\Scripts\python gym_bridge\server.py
//
// Program arguments:
//   1-1              train one level (default)
//   all              train 1-1 .. 8-4 in order, each starting from the previous level's model
//   1-1 5000000      optional second arg: step budget per level (default 3,000,000)
// Stop any time; running again resumes from models/<level>/latest.zip.

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.*;
import java.util.*;

public class Trainer {

    static final int    NUM_ACTIONS     = 7;
    static final int    BATCH           = 32;
    static final int    REPLAY_CAPACITY = Integer.getInteger("mario.replay", 100_000);  // ~0.8 GB of heap per 100k
    static final int    MIN_MEM         = 10_000;
    static final int    TRAIN_EVERY     = Integer.getInteger("mario.trainEvery", 8);  // 8 suits a CPU; a GPU can afford 2
    static final int    TARGET_SYNC     = 10_000;
    static final int    EVAL_EVERY      = 50_000;
    static final double GAMMA           = 0.99;
    static final double EPS_END         = 0.02;
    static final int    EPS_DECAY       = 400_000;
    static final double EPS_TRANSFER    = 0.3;      // start epsilon when reusing the previous level's model
    // Anti-wall shaping. Pushing into a pipe used to score ~0, so the agent learned
    // nothing from it and wasted ~8s per stall. Now: after STALL_GRACE steps (~1.3s)
    // with no new max x, each step costs STALL_PENALTY; at STUCK_LIMIT (~4s) the
    // episode ends as a failure with STUCK_PENALTY. Worst case adds up to about -0.9,
    // just under a death (-1), so a stall is bad but never worth suicide.
    static final int    STUCK_LIMIT     = 60;       // agent steps (~4s game time) with no new max x before giving up
    static final int    STALL_GRACE     = 20;
    static final float  STALL_PENALTY   = 0.01f;
    static final float  STUCK_PENALTY   = 0.5f;
    static final int    EVAL_NOISY      = 4;
    static final double EVAL_NOISY_EPS  = 0.05;
    static final long   DEFAULT_BUDGET  = 3_000_000;
    // Learning-rate decay: once a level has had 1M steps, updates are made smaller
    // (Adam 0.00025 -> 0.0001). Late in training the greedy run kept swinging between
    // good and bad (1521 -> 692); smaller steps make the network settle instead.
    static final long   FINE_TUNE_AFTER = 1_000_000;
    static final double FINE_TUNE_LR    = 0.0001;
    // Rest breaks: every REST_EVERY minutes of training, pause for REST minutes so the
    // laptop isn't working flat out nonstop. Override with -Dmario.restEvery=.. -Dmario.rest=..
    // (minutes; rest=0 turns breaks off). The pause happens between episodes; nothing is lost.
    static final long   REST_EVERY_MS   = Long.getLong("mario.restEvery", 60) * 60_000;
    static final long   REST_MS         = Long.getLong("mario.rest", 5) * 60_000;
    // Checkpoint starts: the emulator is deterministic, so replaying the actions of
    // the furthest run so far lands Mario partway through the level. Half the
    // training episodes start somewhere along that run (biased towards its end),
    // so Mario practises the hard later sections instead of always replaying the
    // easy start. Evaluation always starts from the real beginning.
    static final double CHECKPOINT_PROB = 0.3;      // was 0.5; lowered at 1.55M so the start of the level gets more practice
    static final int    CHECKPOINT_TAIL = 15;       // never start within 15 steps (~1s) of where that run died

    /** actions: every action from the level start, including any replayed prefix. */
    record Episode(float reward, int maxX, boolean flag, int steps, List<Integer> actions, int prefix) {}

    final String level;
    final File dir;
    final MarioEnvironment env;
    final ReplayBuffer mem = new ReplayBuffer(REPLAY_CAPACITY);
    final Random rng = new Random();
    MultiLayerNetwork online, target;
    long steps = 0;
    double epsStart = 1.0;
    double bestScore = -1;
    List<Integer> bestRun = new ArrayList<>();      // actions of the furthest run so far
    int bestRunX = 0;

    public static void main(String[] args) throws Exception {
        String arg = args.length > 0 ? args[0] : "1-1";
        long budget = args.length > 1 ? Long.parseLong(args[1]) : DEFAULT_BUDGET;

        MarioEnvironment env = new MarioEnvironment();
        env.waitForServer();

        if (arg.equals("all")) {
            for (String level : Levels.ALL) {
                if (Levels.isSolved(level)) {
                    System.out.println(level + " already solved, skipping.");
                    continue;
                }
                if (!new Trainer(level, env).train(budget)) {
                    System.out.println("Level " + level + " not solved within " + budget
                        + " steps. Run again with a bigger budget, e.g. program args: all "
                        + (budget * 2));
                    return;
                }
            }
            System.out.println("All 32 levels solved! Run Evaluator to watch the full game.");
        } else {
            Levels.check(arg);
            new Trainer(arg, env).train(budget);
        }
    }

    Trainer(String level, MarioEnvironment env) throws IOException {
        this.level = level;
        this.env = env;
        this.dir = Levels.dir(level);
        dir.mkdirs();

        File latest = new File(dir, "latest.zip");
        String prev = Levels.previous(level);
        File prevModel = prev == null ? null : Levels.findModel(prev);
        if (latest.exists()) {
            online = ModelSerializer.restoreMultiLayerNetwork(latest, true);
            loadProgress();
            System.out.printf("[%s] Resuming from step %d%n", level, steps);
            System.out.printf("[%s] Learning every %d steps, replay memory %d%n", level, TRAIN_EVERY, REPLAY_CAPACITY);
            if (steps >= FINE_TUNE_AFTER) {
                online.setLearningRate(FINE_TUNE_LR);
                System.out.printf("[%s] Fine-tuning: learning rate %.4f%n", level, FINE_TUNE_LR);
            }
        } else if (prevModel != null) {
            online = ModelSerializer.restoreMultiLayerNetwork(prevModel, true);
            epsStart = EPS_TRANSFER;
            System.out.printf("[%s] Starting from %s%n", level, prevModel.getPath());
        } else {
            online = NetworkBuilder.build(NUM_ACTIONS);
            System.out.printf("[%s] Starting from scratch%n", level);
        }
        target = online.clone();
        loadBestRun();
    }

    /** @return true once the level is solved */
    boolean train(long budget) throws Exception {
        long nextEval = (steps / EVAL_EVERY + 1) * EVAL_EVERY;
        int episode = 0;
        long t0 = System.currentTimeMillis(), s0 = steps, lastRest = t0;

        while (steps < budget) {
            Episode ep = runEpisode(currentEps(), true, pickCheckpoint(), null);
            double sps = (steps - s0) * 1000.0 / Math.max(1, System.currentTimeMillis() - t0);
            System.out.printf("[%s] Ep %d | Steps %d | Reward %.2f | MaxX %d%s%s | Eps %.3f | %.0f steps/s%n",
                level, episode++, steps, ep.reward(), ep.maxX(), ep.flag() ? " | FLAG!" : "",
                ep.prefix() > 0 ? " | ckpt " + ep.prefix() : "", currentEps(), sps);

            if (ep.maxX() > bestRunX) {
                bestRunX = ep.maxX();
                bestRun = ep.actions();
                saveBestRun();
            }
            File firstFlag = video("first-flag");
            if (ep.flag() && !firstFlag.exists()) {
                // Replay exactly this run from the level start, recording it.
                System.out.printf("[%s] First flag! Recording %s%n", level, firstFlag.getPath());
                try {
                    env.reset(level, false, ep.actions(), firstFlag.getAbsolutePath());
                } catch (IOException e) {
                    System.out.println("Recording failed: " + e.getMessage());
                }
            }

            if (REST_MS > 0 && System.currentTimeMillis() - lastRest >= REST_EVERY_MS) {
                System.out.printf("[%s] Resting %d min so the laptop gets a break%n", level, REST_MS / 60_000);
                Thread.sleep(REST_MS);
                lastRest = System.currentTimeMillis();
                t0 += REST_MS;  // keep the steps/s figure about training time only
            }

            if (steps >= nextEval) {
                nextEval += EVAL_EVERY;
                save();
                if (evaluate()) {
                    new File(dir, "SOLVED").createNewFile();
                    System.out.printf("[%s] SOLVED at step %d%n", level, steps);
                    return true;
                }
            }
        }
        save();
        return false;
    }

    /** Plays one episode. With learn=true it stores transitions and trains. */
    Episode runEpisode(double eps, boolean learn, List<Integer> prefix, String record)
            throws InterruptedException {
        byte[][] state = null;
        while (state == null) {
            try {
                state = env.reset(level, false, prefix, record);
                if (env.lastResetDone) {  // replay died: shouldn't happen, fall back to a normal start
                    prefix = null;
                    state = env.reset(level, false, null, record);
                }
            } catch (IOException e) {
                System.out.println("Reset failed, retrying in 2s: " + e.getMessage());
                Thread.sleep(2000);
                env.waitForServer();
            }
        }

        float total = 0;
        int maxX = 0, sinceProgress = 0, n = 0;
        boolean flag = false;
        List<Integer> actions = prefix == null ? new ArrayList<>() : new ArrayList<>(prefix);
        while (true) {
            int action = rng.nextDouble() < eps ? rng.nextInt(NUM_ACTIONS) : Policy.greedy(online, state);
            actions.add(action);
            StepResult sr;
            try {
                sr = env.step(action);
            } catch (IOException e) {
                System.out.println("Step failed, abandoning episode: " + e.getMessage());
                Thread.sleep(2000);
                break;
            }
            float r = shapeReward(sr);
            if (sr.marioX() > maxX) { maxX = sr.marioX(); sinceProgress = 0; }
            else sinceProgress++;
            boolean stuck = !sr.done() && sinceProgress >= STUCK_LIMIT;
            if (sinceProgress > STALL_GRACE) r -= STALL_PENALTY;
            if (stuck) r -= STUCK_PENALTY;
            total += r;
            n++;
            flag |= sr.flagGet();

            if (learn) {
                mem.push(state, action, r, sr.nextState(), sr.done() || stuck);
                steps++;
                if (mem.size() >= MIN_MEM && steps % TRAIN_EVERY == 0) learnStep();
                if (steps % TARGET_SYNC == 0) target.setParams(online.params().dup());
            }
            state = sr.nextState();
            // Being stuck ends the episode and is stored as terminal (a failure),
            // so the agent learns that pushing into a wall leads nowhere.
            if (sr.done() || stuck) break;
        }
        return new Episode(total, maxX, flag, n, actions, prefix == null ? 0 : prefix.size());
    }

    /** A prefix of the furthest run to start from, or null for a normal start. */
    List<Integer> pickCheckpoint() {
        int usable = bestRun.size() - CHECKPOINT_TAIL;
        if (usable < 20 || rng.nextDouble() >= CHECKPOINT_PROB) return null;
        int k = (int) (usable * Math.sqrt(rng.nextDouble()));  // sqrt: favour later points
        return k < 1 ? null : bestRun.subList(0, k);
    }

    File video(String kind) {
        File d = new File("videos");
        d.mkdirs();
        return new File(d, level + "-" + kind + ".mp4");
    }

    void saveBestRun() throws IOException {
        StringBuilder sb = new StringBuilder().append(bestRunX).append('\n');
        for (int a : bestRun) sb.append(a);
        try (Writer w = new FileWriter(new File(dir, "best_run.txt"))) { w.write(sb.toString()); }
    }

    void loadBestRun() throws IOException {
        File f = new File(dir, "best_run.txt");
        if (!f.exists()) return;
        List<String> lines = java.nio.file.Files.readAllLines(f.toPath());
        bestRunX = Integer.parseInt(lines.get(0).trim());
        bestRun = new ArrayList<>();
        if (lines.size() > 1) for (char c : lines.get(1).trim().toCharArray()) bestRun.add(c - '0');
        System.out.printf("[%s] Loaded furthest run: x=%d, %d actions%n", level, bestRunX, bestRun.size());
    }

    /**
     * The env's reward is already good (x progress, clock penalty, -15 on death),
     * summed over the 4 skipped frames. Scale it to about [-1, 1] and add a
     * big bonus for reaching the flag.
     */
    static float shapeReward(StepResult sr) {
        float r = Math.max(-1f, Math.min(1f, sr.reward() / 15f));
        if (sr.flagGet()) r += 1f;
        return r;
    }

    /** Double DQN update. */
    void learnStep() {
        List<ReplayBuffer.Transition> batch = mem.sample(BATCH);
        List<byte[][]> s = new ArrayList<>(BATCH), ns = new ArrayList<>(BATCH);
        for (var t : batch) { s.add(t.state()); ns.add(t.nextState()); }
        INDArray states = Policy.toInput(s);
        INDArray next = Policy.toInput(ns);

        INDArray bestNext = online.output(next).argMax(1);   // online net picks the action
        INDArray nextQ = target.output(next);                 // target net scores it
        INDArray q = online.output(states).dup();
        for (int i = 0; i < BATCH; i++) {
            var t = batch.get(i);
            double tgt = t.reward();
            if (!t.done()) tgt += GAMMA * nextQ.getDouble(i, bestNext.getInt(i));
            q.putScalar(i, t.action(), tgt);
        }
        online.fit(states, q);
    }

    /**
     * One greedy run (deterministic, which is what you'll watch) plus a few
     * slightly random runs to check the policy is robust.
     * @return true if the level counts as solved
     */
    boolean evaluate() throws Exception {
        Episode greedy = runEpisode(0.0, false, null, null);
        int clears = 0;
        long sumX = 0;
        for (int i = 0; i < EVAL_NOISY; i++) {
            Episode e = runEpisode(EVAL_NOISY_EPS, false, null, null);
            if (e.flag()) clears++;
            sumX += e.maxX();
        }
        double score = (greedy.flag() ? 10_000 : greedy.maxX()) + clears * 2_000 + sumX / (10.0 * EVAL_NOISY);
        System.out.printf("[%s] EVAL step %d | greedy: %s x=%d | noisy clears %d/%d avgX=%d%n",
            level, steps, greedy.flag() ? "CLEARED" : "failed", greedy.maxX(),
            clears, EVAL_NOISY, sumX / EVAL_NOISY);
        if (score > bestScore) {
            bestScore = score;
            ModelSerializer.writeModel(online, new File(dir, "best.zip"), false);
            System.out.printf("[%s] New best model saved%n", level);
            if (greedy.flag()) {
                // The AI clears the level on its own with no randomness. The game and the
                // network are deterministic, so playing again reproduces it: record that.
                File v = video("ai-clear");
                System.out.printf("[%s] Recording the AI's clear to %s%n", level, v.getPath());
                runEpisode(0.0, false, null, v.getAbsolutePath());
            }
        }
        saveProgress();
        return greedy.flag() && clears >= EVAL_NOISY - 1;
    }

    double currentEps() {
        return Math.max(EPS_END, epsStart - (epsStart - EPS_END) * steps / EPS_DECAY);
    }

    void save() throws IOException {
        ModelSerializer.writeModel(online, new File(dir, "latest.zip"), true);
        saveProgress();
    }

    void saveProgress() throws IOException {
        Properties p = new Properties();
        p.setProperty("steps", Long.toString(steps));
        p.setProperty("epsStart", Double.toString(epsStart));
        p.setProperty("bestScore", Double.toString(bestScore));
        try (Writer w = new FileWriter(new File(dir, "progress.properties"))) {
            p.store(w, "Training progress for " + level);
        }
    }

    void loadProgress() throws IOException {
        File f = new File(dir, "progress.properties");
        if (!f.exists()) return;
        Properties p = new Properties();
        try (Reader r = new FileReader(f)) { p.load(r); }
        steps = Long.parseLong(p.getProperty("steps", "0"));
        epsStart = Double.parseDouble(p.getProperty("epsStart", "1.0"));
        bestScore = Double.parseDouble(p.getProperty("bestScore", "-1"));
    }
}
