#!/usr/bin/env python3
"""Draw a chart from cat_log.csv: cat count over time and average per hour of day.

  python3 cat_chart.py                 -> saves cat_chart.png
  python3 cat_chart.py --log other.csv
"""
import argparse

import matplotlib
matplotlib.use("Agg")                  # draw to a file, no screen needed
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--log", default="cat_log.csv")
p.add_argument("--target", default="cat")
p.add_argument("--out", default="cat_chart.png")
a = p.parse_args()

df = pd.read_csv(a.log, parse_dates=["time"])
df = df[df["target"] == a.target]
if df.empty:
    raise SystemExit(f"No '{a.target}' rows in {a.log} yet.")

by_hour = df.groupby(df["time"].dt.hour)["count"].mean()

fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7))
top.step(df["time"], df["count"], where="post")
top.set_title(f"How many {a.target}s the camera saw")
top.set_ylabel(f"{a.target}s in picture")
top.yaxis.get_major_locator().set_params(integer=True)

bottom.bar(by_hour.index, by_hour.values)
bottom.set_title("Average per hour of the day")
bottom.set_xlabel("hour")
bottom.set_ylabel(f"average {a.target}s")
bottom.set_xticks(range(24))

fig.tight_layout()
fig.savefig(a.out, dpi=120)
print(f"Saved {a.out}  ({len(df)} measurements, max {df['count'].max()} {a.target}s at once)")
