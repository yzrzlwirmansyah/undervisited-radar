# Undervisited Radar

Ranks Roblox games most likely to break out past 100,000 visits within 30 days,
from a snapshot of games with under 25,000 visits.

## Run

```bash
python3 main.py [case-id | input-path]
```

Reads `<case-id>.in` from `INPUT_DIR` (default `/input`) and writes
`<case-id>.out` (`{"ranked": [...]}`) to `OUTPUT_DIR` (default `/output`).
With no argument it processes the single `*.in` file in `INPUT_DIR`.
Python 3.13, standard library only — no network, no randomness, no API keys.

## Approach

A logistic-regression model (weights fitted offline on 12 practice weeks)
scores each eligible game from its daily-visits history: recent level,
log-slope and its square, up-fraction, last-day spike (quadratic term for
the inverted-U shape), favorites and session length, age, level-vs-needed
pace, launch indicators, recent-vs-prior ratio, fit quality (R²) and
pre-window visits. Hard gates first remove one-day-spike traps that never
break out (age < 90 days, spike < 8× median, no single-day log-jump ≥ 1.2,
last-day visits ≥ 10).

Week type is detected from established games (visits ≥ 25,000): if few are
rising and overall drift is negative, the week is a no-breakout week and the
output is the empty list. Otherwise the top 4 games are emitted (10 in a
viral week, when most established games are rising).
