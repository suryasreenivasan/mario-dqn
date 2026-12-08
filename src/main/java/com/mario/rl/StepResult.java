package com.mario.rl;

/** One agent step (4 emulator frames). reward is the env's raw summed reward. */
public record StepResult(
    byte[][] nextState,
    float    reward,
    boolean  done,
    int      marioX,
    int      score,
    int      lives,
    boolean  flagGet,
    int      world,
    int      stage
) {}
