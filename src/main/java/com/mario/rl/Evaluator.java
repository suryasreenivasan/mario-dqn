package com.mario.rl;
// Watch the trained agent. Needs server.py running (it opens the game window).
// Program arguments:  all (default, full game, switches model per level) | 1-1 | ...

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;

public class Evaluator {

    public static void main(String[] args) throws Exception {
        String level = args.length > 0 ? args[0] : "all";
        int episodes = args.length > 1 ? Integer.parseInt(args[1]) : 3;
        if (!level.equals("all")) Levels.check(level);

        MarioEnvironment env = new MarioEnvironment();
        env.waitForServer();
        Policy policy = new Policy();

        for (int episode = 0; episode < episodes; episode++) {
            byte[][] state = env.reset(level, true);
            String current = level.equals("all") ? "1-1" : level;
            int cleared = 0, steps = 0, maxX = 0, sinceProgress = 0;
            StepResult sr;
            do {
                MultiLayerNetwork net = policy.forLevel(current);
                sr = env.step(Policy.greedy(net, state));
                state = sr.nextState();
                steps++;
                if (sr.marioX() > maxX) { maxX = sr.marioX(); sinceProgress = 0; }
                else if (++sinceProgress >= 75) {  // ~5s stuck against a wall: give up on this try
                    System.out.println("  Stuck at x=" + sr.marioX() + ", restarting");
                    break;
                }
                if (sr.flagGet()) {
                    cleared++;
                    System.out.println("  Cleared " + current + "!");
                }
                if (level.equals("all")) {
                    String now = sr.world() + "-" + sr.stage();
                    if (!now.equals(current)) { maxX = 0; sinceProgress = 0; }
                    current = now;
                }
            } while (!sr.done());

            System.out.printf("Episode %d | Steps %d | Levels cleared %d | Ended at %d-%d x=%d | Score %d%n",
                episode, steps, cleared, sr.world(), sr.stage(), sr.marioX(), sr.score());
        }
    }
}
