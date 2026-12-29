// A host policy over a rig fit report. Never modify a weight in this process.
import { readFileSync } from "node:fs";

const message = JSON.parse(readFileSync(0, "utf8"));
if (message.protocol !== "dcc-compute/stdio-2" || message.version !== 2 ||
    message.operation !== "review_fit") process.exit(2);

const { revision, ids, before_m, after_m, peak_m, limit_m } = message.arguments;
if (!ids.length || new Set(ids).size !== ids.length ||
    !Number.isFinite(limit_m) || limit_m < 0 ||
    ![before_m, after_m, peak_m].every(values => values.length === ids.length &&
        values.every(n => Number.isFinite(n) && n >= 0))) process.exit(2);

const result = { revision, improved: [], unchanged: [], review: [] };
for (const [i, id] of ids.entries()) {
    if (peak_m[i] > limit_m || after_m[i] > before_m[i]) result.review.push(id);
    else if (after_m[i] < before_m[i]) result.improved.push(id);
    else result.unchanged.push(id);
}
process.stdout.write(JSON.stringify(result));
