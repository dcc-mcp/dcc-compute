import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const [client, binary, domain, command] = process.argv.slice(2);
const { capabilities, invokeRaw } = await import(pathToFileURL(client));
if (domain) console.log(invokeRaw(binary, domain, command, readFileSync(0, "utf8")));
else console.log(JSON.stringify(capabilities(binary)));
