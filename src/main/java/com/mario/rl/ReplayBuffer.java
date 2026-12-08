package com.mario.rl;

import java.util.*;

/**
 * Circular experience buffer. States are byte frame stacks that share frames
 * with neighbouring states, so each transition costs about one 7 KB frame:
 * 100k transitions is roughly 0.8 GB instead of the ~20 GB float copies would take.
 */
public class ReplayBuffer {

    public record Transition(
        byte[][] state, int action, float reward,
        byte[][] nextState, boolean done) {}

    private final Transition[] buffer;
    private int pos = 0, size = 0;
    private final Random rng = new Random();

    public ReplayBuffer(int capacity) {
        buffer = new Transition[capacity];
    }

    public void push(byte[][] s, int a, float r, byte[][] ns, boolean done) {
        buffer[pos] = new Transition(s, a, r, ns, done);
        pos = (pos + 1) % buffer.length;
        if (size < buffer.length) size++;
    }

    public List<Transition> sample(int n) {
        List<Transition> batch = new ArrayList<>(n);
        for (int i = 0; i < n; i++)
            batch.add(buffer[rng.nextInt(size)]);
        return batch;
    }

    public int size() { return size; }
}
