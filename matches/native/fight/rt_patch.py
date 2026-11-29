#!/usr/bin/env python3
# The real-time control's timing patch (native/findings/brain_v4_skill.md, 23.10): aiinterface/AIController.java with each player's processing time
# per frame counted (late past 16.67 ms), written to rt-p1.json / rt-p2.json in the game's directory at each round's end. usage: rt_patch.py FILE
import sys
p = sys.argv[1]; s = open(p).read()
a = "    	        this.ai.processing();\n"
assert a in s
s = s.replace(a, "    	        long rt0 = System.nanoTime(); this.ai.processing(); rtNote(System.nanoTime() - rt0);\n")
java = r'''    private long rtCalls, rtLate, rtMax, rtSum; private long[] rtHist = new long[8];   // patch (23.10): processing time per frame: under 4, 8, 12, 16.67, 25, 33, 50 ms, over
    private void rtNote(long ns) {
        double ms = ns / 1e6; rtCalls++; rtSum += ns; if (ns > rtMax) rtMax = ns; if (ms > 16.67) rtLate++;
        rtHist[ms < 4 ? 0 : ms < 8 ? 1 : ms < 12 ? 2 : ms < 16.67 ? 3 : ms < 25 ? 4 : ms < 33.3 ? 5 : ms < 50 ? 6 : 7]++;
    }
    private void rtWrite() {
        try (java.io.FileWriter w = new java.io.FileWriter("rt-" + (this.playerNumber ? "p1" : "p2") + ".json")) {
            w.write("{\"calls\": " + rtCalls + ", \"late\": " + rtLate + ", \"max_ms\": " + rtMax / 1e6 + ", \"mean_ms\": " + (rtCalls > 0 ? rtSum / 1e6 / rtCalls : 0) + ", \"hist\": " + java.util.Arrays.toString(rtHist) + "}\n");
        } catch (java.io.IOException e) { }
    }
    public Key input() {'''
assert "    public Key input() {" in s
s = s.replace("    public Key input() {", java, 1)
b = "            \tthis.ai.roundEnd(roundResult);"
assert b in s
s = s.replace(b, b + " rtWrite();", 1)
open(p, 'w').write(s)
