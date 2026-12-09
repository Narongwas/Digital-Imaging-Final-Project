"""Count OSV-5M images and sequences per country by streaming train.csv or test.csv (no file saved).
Usage: curl -sL https://huggingface.co/datasets/osv5m/osv5m/resolve/main/train.csv | python scripts/count_osv5m_countries.py scripts/osv5m_train_counts.json
(test.csv into scripts/osv5m_test_counts.json the same way)"""

import csv
import io
import json
import sys

out = sys.argv[1]
stream = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", newline="")
r = csv.reader(stream)
header = next(r)
ci, si = header.index("country"), header.index("sequence")
counts, seqs, n = {}, {}, 0
for row in r:
    c = row[ci]
    counts[c] = counts.get(c, 0) + 1
    seqs.setdefault(c, set()).add(row[si])
    n += 1
with open(out, "w", encoding="utf-8") as f:
    json.dump(
        {
            "header": header,
            "rows": n,
            "counts": counts,
            "sequences": {k: len(v) for k, v in seqs.items()},
        },
        f,
    )
print("rows", n, "countries", len(counts))
