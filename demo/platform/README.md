# ATHENEI platform demo

A demo of the ATHENEI platform: every bioreactor run gets a day-12 forecast from its first six days, with an 80% interval, the day growth stalls, and the probability of missing the harvest target.

![Platform demo](screenshot.png)

Demo video (47 s): [`athenei-demo.mp4`](athenei-demo.mp4)

All numbers on the page are computed with the open libraries, on simulated runs:

- `prolifot.ProlifOT` fits unbalanced OT couplings between the day 0–6 snapshots and simulates a transport-and-growth ensemble to day 12.
- `atheneiot.PopulationTrajectory` interpolates the cell-state distribution between measured days.
- `prolifot.wfr_distance` measures how far the population moved and grew in each interval.

The runs come from the simulator in [prolifot-gym](https://github.com/jimenasegurab/prolifot-gym), which has ground truth, so completed runs show the forecast next to what actually happened. Media formulation values are illustrative; regulatory exports are planned, not built.

## Rebuild

```bash
pip install atheneiot prolifot prolifot-gym
python build_data.py          # writes data.json (about 2.5 minutes)
python -c "open('index.html','w').write(open('template.html').read().replace('__DATA__', open('data.json').read()))"
```

Open `index.html` in a browser. It is a single self-contained file.

## Video

`record_video.py` films a walkthrough of `index.html` with Playwright (captions are drawn in the page). Convert the recording with:

```bash
ffmpeg -ss 0.8 -i raw/*.webm -vf fps=30,format=yuv420p -c:v libx264 -crf 18 -preset veryfast -movflags +faststart -an athenei-demo.mp4
```
