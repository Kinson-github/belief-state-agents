import glob, json, os
from collections import Counter

data_path = os.path.expanduser("~/.cache/alfworld/json_2.1.1/valid_unseen")
games = sorted(glob.glob(os.path.join(data_path, "**", "game.tw-pddl"), recursive=True))

task_types = Counter()
solvable_types = Counter()

for g in games:
    task_dir = g.split("valid_unseen/")[-1].split("/")[0]
    parts = task_dir.split("-")
    task_type = parts[0]
    task_types[task_type] += 1

    with open(g) as f:
        data = json.load(f)
    if data.get("solvable"):
        solvable_types[task_type] += 1

print("Total games:", sum(task_types.values()))
print("Solvable:  ", sum(solvable_types.values()))
print()
print("Task Type                               Total  Solvable")
print("-" * 58)
for t in sorted(task_types.keys()):
    total = task_types[t]
    solv = solvable_types[t]
    print("  %-38s %4d     %4d" % (t, total, solv))
