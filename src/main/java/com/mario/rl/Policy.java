package com.mario.rl;

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.util.*;

import static com.mario.rl.MarioEnvironment.*;

/** Network input conversion, greedy actions, and per-level model loading for playback. */
public class Policy {

    private final Map<File, MultiLayerNetwork> cache = new HashMap<>();

    /** The model trained for this level (or the closest earlier one). */
    public MultiLayerNetwork forLevel(String level) throws Exception {
        File f = Levels.findModel(level);
        if (f == null)
            throw new IllegalStateException("No trained model for " + level
                + " or any earlier level. Run Trainer first.");
        MultiLayerNetwork net = cache.get(f);
        if (net == null) {
            System.out.println("Level " + level + ": using " + f.getPath());
            net = ModelSerializer.restoreMultiLayerNetwork(f, false);
            cache.put(f, net);
        }
        return net;
    }

    public static INDArray toInput(List<byte[][]> states) {
        int n = states.size();
        float[] data = new float[n * STACK * FRAME];
        int p = 0;
        for (byte[][] st : states)
            for (byte[] f : st)
                for (int i = 0; i < FRAME; i++)
                    data[p++] = (f[i] & 0xFF) / 255f;
        return Nd4j.create(data).reshape(n, STACK, H, W);
    }

    /** The network's Q-value (expected future reward) for each action in this state. */
    public static float[] qValues(MultiLayerNetwork net, byte[][] state) {
        return net.output(toInput(Collections.singletonList(state))).toFloatVector();
    }

    public static int greedy(MultiLayerNetwork net, byte[][] state) {
        return net.output(toInput(Collections.singletonList(state))).argMax(1).getInt(0);
    }
}
