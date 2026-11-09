import argparse, json, sys
p = argparse.ArgumentParser()
p.add_argument("--baseline"); p.add_argument("--results"); p.add_argument("--tolerance", type=float, default=0.05)
a = p.parse_args()
base, res = json.load(open(a.baseline)), json.load(open(a.results))
failed = [m for m in base if res.get(m, 0) < base[m] - a.tolerance]
for m in base: print(f"{m}: baseline={base[m]:.3f} now={res.get(m, 0):.3f}")
sys.exit(1 if failed else 0)
