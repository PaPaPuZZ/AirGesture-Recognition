# MPU6050 baseline before PCB integration

Session 20261227_173610_680546 • December 27, 2026 • Large vertical air gestures, one keypress per character, supplied spaces, four seconds at 20 Hz.

**44 of 61 positions (72.13%) produced the intended first choice on the first capture.** Seven positions needed one or more retries for sensor errors. After those retries, 49 of 61 (80.33%) were correct and 60 of 61 (98.36%) included the target among three candidates. Only GREEN matched an entire prompted block. These figures measure prompted input with known digit or letter mode. They do not establish continuous handwriting accuracy.

| Task | Attempts | Rejected | First choice after retries | Top three after retries |
|---|---:|---:|---:|---:|
| Digits | 17 | 1 | 12/16 | 16/16 |
| Alphabet | 31 | 5 | 22/26 | 25/26 |
| Words | 15 | 5 | 9/10 | 10/10 |
| Sentence | 9 | 0 | 6/9 | 9/9 |

## Capture integrity

All 5,650 numeric records matched the raw serial bytes in the capture traces. All 61 accepted captures contained 80 consecutive samples with device intervals of 49–51 ms. Each of the 11 rejects had 70 readings, three INVALID_SENSOR messages and a SENSOR_RECOVERY message. The exact cause remains unresolved. P and R (attempts 28 and 36) contained large spikes visible in the raw stream. Both scored correctly and remain included.

## Recognition

The saved rankings yielded 49 firsts, six seconds, five thirds and one miss (Y ranked behind M, N and K). The ensemble scored 49/61, DTW 46/61, RF 44/61 and CNN 40/61. This audit checked saved outputs against targets and summaries without rerunning model inference.

9 appeared in all 16 digit shortlists and won five times despite being prompted once. All three Ds ranked behind P or R. Ten of twelve errors occurred on positions with no rejected capture. The errors cannot be assigned to drawing technique from these logs alone.

## PCB comparison

Keep the frozen models, gesture size, orientation, units, axis order, sampling and prompts fixed for a paired run. Check stationary and moving streams before scoring. Report retries, first-capture success, accepted Top-1 and Top-3, and exact block matches separately. Repeat across sessions with balanced randomized digits and D/P/R examples before adjusting weights. Reserve fresh prompts for evaluation.

The companion CSV has one row per capture. Blank rank denotes a rejected capture and miss means the target fell outside the three candidates. The original ZIP SHA-256 is 690db18cda5fe29283b4391b4a4a7eede41686c07520439cdce5940c9d79d88a.
