package com.mario.rl;

import java.io.File;
import java.util.*;

/**
 * The 32 levels and where each one's model lives:
 * models/&lt;level&gt;/best.zip, latest.zip, progress.properties, SOLVED.
 */
public final class Levels {
    public static final List<String> ALL;
    static {
        List<String> l = new ArrayList<>();
        for (int w = 1; w <= 8; w++)
            for (int s = 1; s <= 4; s++)
                l.add(w + "-" + s);
        ALL = Collections.unmodifiableList(l);
    }

    private Levels() {}

    public static File dir(String level) {
        return new File("models", level);
    }

    public static String previous(String level) {
        int i = ALL.indexOf(level);
        return i > 0 ? ALL.get(i - 1) : null;
    }

    public static boolean isSolved(String level) {
        return new File(dir(level), "SOLVED").exists();
    }

    /** Best model for a level, falling back to earlier levels' models. Null if none. */
    public static File findModel(String level) {
        for (String l = level; l != null; l = previous(l)) {
            for (String name : new String[]{"best.zip", "latest.zip"}) {
                File f = new File(dir(l), name);
                if (f.exists()) return f;
            }
        }
        return null;
    }

    public static void check(String level) {
        if (!ALL.contains(level))
            throw new IllegalArgumentException("Unknown level '" + level + "' (use 1-1 .. 8-4)");
    }
}
