import { $ } from "bun";

// TLA-ts can't load the result JSON, Vite, or the browser. Keep the actual
// decision code in the models and replace only its inputs and I/O boundaries.
const out = process.argv[2];
if (!out) throw new Error("Pass an output directory for the generated models");

function between(text: string, from: string, to: string) {
  const start = text.indexOf(from);
  const end = text.indexOf(to, start);
  if (start < 0 || end < 0) throw new Error(`Check model boundaries: ${from} ... ${to}`);
  return text.slice(start, end);
}

const data = (await Bun.file("src/data.ts").text()).replaceAll("\r\n", "\n");
const required = between(data, "function required", "const first =");
const median = required + between(data, "function median", "\n\n");
const timings = required +
  between(data, "function median", "export const overview").replaceAll("export const ", "const ");
const bar = between(await Bun.file("src/main.tsx").text(), "const span =", "if (!vertical)");
const traces = await $`bun verify/observe.ts`.json();
const cases = Object.keys(traces).map(name => JSON.stringify(name)).join(" | ");
const render = `type Scenario = ${cases};\nconst traces = ${JSON.stringify(traces, null, 2)};`;
for (const [name, source] of Object.entries({timings, median, bar, render})) {
  const model = await Bun.file(`verify/${name}.tla.ts.in`).text();
  if (!model.includes("// Insert source")) throw new Error(`Missing insertion point in ${name}`);
  await Bun.write(`${out}/${name}.tla.ts`, model.replace("// Insert source", () => source));
}
