# Gait with two MG24 boards (one per ankle) - two separate programs

Student prototype, NOT a medical device. Everything in demo/ and examples/ is SYNTHETIC rehearsal data.

    pip install -r requirements.txt

## Program 1 - capture_analyze.py  (record, filter, graph, compare)
1. Flash firmware/GaitLogger/GaitLogger.ino on both boards; set `ACCEL_RANGE_G 16` (ankle impacts are hard).
2. Strap one board on each ankle (same orientation). Find the two serial ports.
3. Record, once per walk (metronome = terminal bell, set the same --bpm you will analyse with):
       python capture_analyze.py record --left COM5 --right COM6 --name normal --bpm 100
       python capture_analyze.py record --left COM5 --right COM6 --name limp   --bpm 100
   Stomp BOTH feet together on beat 2 (this lines the two boards' clocks up), stand still to beat 4, then walk on the beat.
4. Analyse / compare:
       python capture_analyze.py analyze normal limp --bpm 100
   Rehearse without hardware:  `python capture_analyze.py analyze normal limp --bpm 100 --data demo`

Filters (zero-phase): Butterworth high-pass 0.25 Hz -> Butterworth low-pass 20 Hz -> 5-sample moving average.
Then heel strikes -> step times -> cadence, step-time variability, left/right step difference,
left/right impact difference, and the share of steps that fall on the metronome beat (+-15 %).
Output in results/: fig1_filters, fig2_fft, fig3_beat, fig4_summary, summary.csv, one .json per run.

## Program 2 - showcase.py  (two black lines, side by side)
Uses only the .json files from program 1:
    python showcase.py normal limp                                   (window)
    python showcase.py normal limp --save walks.gif                  (or .mp4)
    python showcase.py normal limp --a-start 3 --b-start 5 --seconds 8   (pick which part of each walk)
    python showcase.py normal limp --plain                           (only the two lines)

## Limits (say these in the report)
- Step timing is measured; the leg swing angles are a generic drawing (swing scaled by impact strength).
- Left/right step difference is good to about 2 percentage points (up to ~5) in synthetic tests, if the stomp is found.
- The 5 % / 80 % / 10 % / 25 % limits are placeholders, not clinical values.
- The board code and the record command were tested with a fake serial port only, never on real boards.
