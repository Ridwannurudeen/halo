"""Print the cost guard's usage log: total micro-USD and counted message/tool checks per snapshot."""

import json

from wc_client import HERE

for line in (HERE / "usage-log.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    usage = row["usage"]
    print(
        row["at"][:19],
        row["kind"],
        usage["total_micros"],
        usage["message"]["count"],
        usage["tool"]["count"],
    )
