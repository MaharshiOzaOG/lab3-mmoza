"""What score would a PERFECT model get if its text is cut at the eval's default length? usage: cutoff_check.py <multiply folder>"""
import json, sys, glob, os
sys.path.insert(0, "/home/user/audit/checks")
from common import TOK, answer_of
for cut in (170, 400):
    out = {}
    for f in sorted(glob.glob(sys.argv[1] + "/*/test.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        out[os.path.basename(os.path.dirname(f))] = round(sum(answer_of(TOK.decode((TOK.encode(q["completion"], add_special_tokens=False))[:cut])) == q["answer"] for q in rows) / len(rows), 3)
    print("perfect answers cut at", cut, "tokens score:", out)
