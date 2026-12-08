package com.mario.rl;
// Serves actions to gym_bridge/watch.py on port 6000.
// POST /action {"obs": base64 of 4 stacked 84x84 frames, "level": "1-1"} -> {"action": n, "q": [7 floats]}
// Optional: -Dmario.model=path/to/model.zip serves that model for every level.

import com.google.gson.*;
import com.sun.net.httpserver.*;

import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;

import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Base64;

import static com.mario.rl.MarioEnvironment.*;

public class ActionServer {

    public static void main(String[] args) throws Exception {
        Policy policy = new Policy();
        String fixed = System.getProperty("mario.model");
        MultiLayerNetwork fixedNet = fixed == null ? null
            : org.deeplearning4j.util.ModelSerializer.restoreMultiLayerNetwork(new java.io.File(fixed), false);
        if (fixedNet == null) policy.forLevel("1-1"); // fail fast if nothing is trained yet
        else System.out.println("Serving " + fixed + " for every level");
        Gson gson = new Gson();

        HttpServer server = HttpServer.create(new InetSocketAddress(6000), 0);
        server.createContext("/action", exchange -> {
            int code = 200;
            String response;
            try {
                JsonObject req = gson.fromJson(
                    new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8),
                    JsonObject.class);
                byte[] all = Base64.getDecoder().decode(req.get("obs").getAsString());
                byte[][] state = new byte[STACK][FRAME];
                for (int c = 0; c < STACK; c++)
                    System.arraycopy(all, c * FRAME, state[c], 0, FRAME);
                String level = req.has("level") ? req.get("level").getAsString() : "1-1";
                float[] q;
                synchronized (policy) {
                    q = Policy.qValues(fixedNet != null ? fixedNet : policy.forLevel(level), state);
                }
                int action = 0;
                for (int i = 1; i < q.length; i++) if (q[i] > q[action]) action = i;
                response = "{\"action\":" + action + ",\"q\":" + gson.toJson(q) + "}";
            } catch (Exception e) {
                e.printStackTrace();
                code = 500;
                response = "{\"error\":\"" + e.getMessage() + "\"}";
            }
            byte[] out = response.getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(code, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
        System.out.println("Action server on port 6000. Run gym_bridge\\watch.py to see Mario play.");
    }
}
