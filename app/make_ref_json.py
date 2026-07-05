# Usage:
#   python -u make_ref_json.py --src data/nap_image/points.json --out data/nap_image/points_ref.json
#
# Reads a JSON with keys: A, B, C, E, P1, P2
# Writes a JSON that also contains:
#   REF_A=A, REF_B=B, REF_C=C,
#   REF_RIGHT_A=P1 (adjacent port in other column),
#   REF_NEXT_A=P2  (next port below in same column)

import json, argparse, os, sys

def main():
    ap = argparse.ArgumentParser("Convert A,B,C,E,P1,P2 to REF_* JSON")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.src, "r", encoding="utf-8") as f:
        data = json.load(f)

    missing = [k for k in ["A","B","C","E","P1","P2"] if k not in data]
    if missing:
        print(f"[ERROR] missing keys in {args.src}: {missing}")
        sys.exit(1)

    # Copy original points through
    out = dict(data)

    # Map to the explicit references used by the 3D-first+margin script
    out["REF_A"]        = data["A"]
    out["REF_B"]        = data["B"]
    out["REF_C"]        = data["C"]
    out["REF_RIGHT_A"]  = data["P1"]  # A of adjacent port in the other column
    out["REF_NEXT_A"]   = data["P2"]  # A of the next port below in same column

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] wrote {args.out}")

if __name__ == "__main__":
    main()
