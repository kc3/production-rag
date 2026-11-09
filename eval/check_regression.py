import argparse
import json
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--tolerance", type=float, default=0.05)
    a = p.parse_args()

    base, res = load(a.baseline), load(a.results)
    failed = [m for m in base if res.get(m, 0) < base[m] - a.tolerance]
    for m in base:
        print(f"{m}: baseline={base[m]:.3f} now={res.get(m, 0):.3f}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
