"""Independent adapter policy. It receives no vertex buffers or host handle."""
import json
import sys

message = json.loads(sys.stdin.buffer.read().decode("utf-8"))
if (message["protocol"], message["operation"], message["version"]) != (
        "dcc-compute/stdio-1", "route_for_review", 1):
    sys.exit(2)
args = message["arguments"]
ids = args["query_ids"]
statuses = args["statuses"]
if len(ids) != len(statuses) or len(set(ids)) != len(ids):
    sys.exit(2)
groups = {"matched": [], "ambiguous": [], "unmapped": []}
for key, status in zip(ids, statuses):
    if status not in groups:
        sys.exit(2)
    groups[status].append(key)
print(json.dumps(dict(revision=args["revision"], accepted=groups["matched"],
                      review=groups["ambiguous"], unmapped=groups["unmapped"])))
