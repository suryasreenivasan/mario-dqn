package com.mario.rl;

import com.google.gson.*;
import okhttp3.*;

import java.io.IOException;
import java.util.*;
import java.util.concurrent.TimeUnit;

/**
 * Talks to gym_bridge/server.py. A state is 4 stacked 84x84 grayscale frames,
 * kept as byte[4][7056]; consecutive states share frame arrays, which keeps
 * the replay buffer small.
 */
public class MarioEnvironment {
    public static final int W = 84, H = 84, STACK = 4, FRAME = W * H;
    private static final MediaType JSON_MT = MediaType.parse("application/json");

    private final String base;
    private final OkHttpClient http = new OkHttpClient.Builder()
        .readTimeout(60, TimeUnit.SECONDS)
        .build();
    private final Gson gson = new Gson();
    private final Deque<byte[]> stack = new ArrayDeque<>();

    public MarioEnvironment() {
        this(System.getProperty("mario.bridge", "http://localhost:5000"));
    }

    public MarioEnvironment(String base) {
        this.base = base;
    }

    /** Blocks until server.py answers, so start order doesn't matter. */
    public void waitForServer() throws InterruptedException {
        long last = 0;
        while (true) {
            try (Response r = http.newCall(new Request.Builder().url(base + "/health").build()).execute()) {
                if (r.isSuccessful()) return;
            } catch (IOException ignored) {
            }
            if (System.currentTimeMillis() - last > 10_000) {
                System.out.println("Waiting for the Python bridge at " + base
                    + " (run: gym_bridge\\venv\\Scripts\\python gym_bridge\\server.py)");
                last = System.currentTimeMillis();
            }
            Thread.sleep(1000);
        }
    }

    /** @param level "1-1".."8-4", or "all" for the full game */
    public byte[][] reset(String level, boolean render) throws IOException {
        return reset(level, render, null, null);
    }

    /** True if the last reset's replay ended the episode (death/flag during replay). */
    public boolean lastResetDone = false;

    /**
     * @param replay actions to replay from the start before handing over (the
     *               emulator is deterministic, so this lands in the same state every time)
     * @param record absolute .mp4 path to record this episode to, or null
     */
    public byte[][] reset(String level, boolean render, List<Integer> replay, String record) throws IOException {
        JsonObject req = new JsonObject();
        req.addProperty("level", level);
        req.addProperty("render", render);
        if (replay != null && !replay.isEmpty()) {
            JsonArray arr = new JsonArray();
            for (int a : replay) arr.add(a);
            req.add("replay", arr);
        }
        if (record != null) req.addProperty("record", record);
        JsonObject obj = post("/reset", req);
        lastResetDone = obj.has("done") && obj.get("done").getAsBoolean();
        byte[] frame = decode(obj);
        stack.clear();
        for (int i = 0; i < STACK; i++) stack.addLast(frame);
        return snapshot();
    }

    public StepResult step(int action) throws IOException {
        JsonObject req = new JsonObject();
        req.addProperty("action", action);
        JsonObject obj = post("/step", req);
        stack.addLast(decode(obj));
        if (stack.size() > STACK) stack.pollFirst();
        JsonObject info = obj.getAsJsonObject("info");
        return new StepResult(
            snapshot(),
            obj.get("reward").getAsFloat(),
            obj.get("done").getAsBoolean(),
            info.get("x_pos").getAsInt(),
            info.get("score").getAsInt(),
            info.get("life").getAsInt(),
            info.get("flag_get").getAsBoolean(),
            info.get("world").getAsInt(),
            info.get("stage").getAsInt());
    }

    private JsonObject post(String path, JsonObject body) throws IOException {
        Request req = new Request.Builder()
            .url(base + path)
            .post(RequestBody.create(body.toString(), JSON_MT))
            .build();
        try (Response resp = http.newCall(req).execute()) {
            if (!resp.isSuccessful()) throw new IOException("HTTP " + resp.code() + " from " + path);
            return gson.fromJson(resp.body().string(), JsonObject.class);
        }
    }

    private static byte[] decode(JsonObject obj) {
        byte[] f = Base64.getDecoder().decode(obj.get("obs").getAsString());
        if (f.length != FRAME) throw new IllegalStateException("Bad frame size " + f.length);
        return f;
    }

    private byte[][] snapshot() {
        return stack.toArray(new byte[0][]);
    }
}
