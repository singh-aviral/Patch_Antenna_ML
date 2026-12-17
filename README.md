# Designing a patch antenna with machine learning

I wanted to see if a small neural network could learn how a microstrip patch antenna behaves well enough to design one for me. Short answer: yes, with one catch.

## Setup
- Inset-fed rectangular patch on FR4 (1.6 mm), simulated in Ansys HFSS Student 2025 R2
- Fully scripted with PyAEDT, so the model, the simulations and the results all come from one Python file
- Three design variables: patch length L, width W and inset depth y0

## How it works
1. **Data.** 60 designs picked with Latin hypercube sampling and simulated in HFSS (about 40 s each). The full S11 curve from 1.5 to 3.5 GHz is saved for every design.
2. **Surrogate.** A small MLP (scikit-learn) learns to predict the whole S11 curve from (L, W, y0). Mean test error: 0.75 dB.
3. **Inverse design.** Differential evolution searches the surrogate for the dimensions that give the lowest S11 at a target frequency. This takes seconds instead of hours.
4. **Active learning.** HFSS checks the suggested design. If it misses, that result goes back into the dataset, the model retrains, and it tries again.

## Results
| Target | Rounds | L / W / y0 (mm) | HFSS S11 |
|---|---|---|---|
| 2.45 GHz | 1 | 28.13 / 41.04 / 7.99 | -25.3 dB |
| 2.35 GHz | 3 | 29.37 / 40.89 / 7.60 | -16.9 dB |
| 2.55 GHz | 1 | 26.95 / 44.00 / 7.79 | -15.1 dB |

[PLOT]

## What I learned
- **Check which dimension moves which dip.** Early on, my optimizer happily tuned a dip that turned out to be a feed-line effect, not the patch resonance. Changing L didn't move it, which gave it away.
- **Surrogates lie where they have no data.** At 2.35 GHz the model first predicted -22 dB, but HFSS said -1.9 dB. It had pushed W to the edge of the range, where it had seen almost no samples. Two rounds of active learning fixed that.
- **63 simulations in total** were enough to design for three different frequencies.

## Run it
    pip install -r requirements.txt
    python project1_full.py

You need Ansys Electronics Desktop (the Student Version works). If it stops, run it again and it picks up where it left off.