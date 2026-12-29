import { capabilities, invokeRaw } from "../node/dcc_compute.mjs";
import { readFileSync } from "node:fs";
const [binary, domain, command] = process.argv.slice(2);
if (domain) console.log(invokeRaw(binary, domain, command, readFileSync(0, "utf8")));
else console.log(JSON.stringify(capabilities(binary)));
