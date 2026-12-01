# -*- coding: utf-8 -*-
"""Run all analyses in order. Usage: python -I code/run_all.py"""
import os
import sys
import time
import subprocess

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = [
    "task1_centrality.py",
    "task2_communities.py",
    "task3_robustness.py",
    "task4_topology.py",
    "task5_link_prediction.py",
    "task6_temporal.py",
    "q1_multilayer.py",
]


def main():
    t0 = time.time()
    for i, task in enumerate(TASKS, start=1):
        path = os.path.join(BASE, "code", task)
        print("\n" + "=" * 70)
        print(f"[{i}/{len(TASKS)}] {task}")
        print("=" * 70, flush=True)
        t = time.time()
        subprocess.check_call([sys.executable, "-I", path], cwd=BASE)
        print(f"[{i}/{len(TASKS)}] done in {time.time() - t:.1f}s", flush=True)
    print(f"\nAll tasks finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
