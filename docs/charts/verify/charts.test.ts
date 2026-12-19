import { expect, test } from "bun:test";
import { deepStrictEqual } from "node:assert";
import packaged from "../../../results/fast-package.json";
import frontier from "../../../results/frontier/summary.json";
import holdout from "../../../results/frontier/holdout-native-format.json";
import recorded from "../../assets/chart-data.json";

const policy = frontier.recommended_variant;
const entry = frontier.rows.find(row => row.policy === policy)!;
const full = (await import(`../../../${entry.source}`)).default;

test("the committed reports reproduce every chart value and source path", async () => {
  const {chartData, chartSources} = await import("../src/data.ts");
  const {provenance, ...values} = recorded;
  deepStrictEqual(chartData, values);
  deepStrictEqual(chartSources, provenance.chartSources);
});

// Bun shares the JSON imports. Reload only the reader and undo each change
// so a failure in one report can't cause the next test to pass.
function rejects(name: string, target: object, field: string, value: unknown) {
  test(name, async () => {
    const previous = Reflect.get(target, field);
    expect(previous).toBeDefined();
    if (value === undefined) Reflect.deleteProperty(target, field);
    else Reflect.set(target, field, value);
    try {
      await expect(import(`../src/data.ts?${name}`)).rejects.toThrow(/benchmark|summary|sample|round|validation|accepted/i);
    } finally {
      Reflect.set(target, field, previous);
    }
  });
}

rejects("missingChanging", packaged.summary, "changing", undefined);
rejects("ownership", packaged.parity, "owned_outputs", false);
rejects("closeTwice", packaged.lifecycle, "idempotent_close", false);
rejects("closedRequest", packaged.lifecycle, "closed_request_rejected", false);
rejects("source", entry, "source", "results/benchmark.json");
rejects("original", entry, "original_exact", false);
rejects("holdout", entry.holdout!, "all_exact", false);
rejects("rawLogits", full.validation, "exact_logits_all", false);
rejects("rawHoldout", Reflect.get(holdout.variants, policy), "all_exact", false);
for (const [workload, variants] of Object.entries(entry.timings)) {
  for (const variant of ["native", policy]) {
    const stats = Reflect.get(variants, variant);
    const label = variant === policy ? "candidate" : "native";
    rejects(`${workload}-${label}-median`, stats, "p50_ms", 42);
    rejects(`${workload}-${label}-count`, stats, "samples", 249);
  }
}

type Round = {case: string; variant: string; round: number; samples_ms: number[]};
function checkRounds(name: string, rows: Round[], variant: string) {
  const [first, second] = rows.filter(row => row.case === "1-short" && row.variant === variant);
  rejects(`${name}Duplicate`, second, "round", first.round);
  rejects(`${name}Unpaired`, second, "round", 100);
  const values = second.samples_ms;
  rejects(`${name}Negative`, values, String(values.indexOf(Math.min(...values))), -1);
  test(`${name}Unequal`, async () => {
    // Preserve both the pooled median and total count.
    values.push(first.samples_ms.pop()!);
    try {
      await expect(import(`../src/data.ts?${name}Unequal`)).rejects.toThrow(/round|sample/i);
    } finally {
      first.samples_ms.push(values.pop()!);
    }
  });
}
checkRounds("package", packaged.fixed.rows, "balanced");
checkRounds("frontier", full.timings.rows, policy);

const traces: Record<string, string[]> = await Bun.$`bun verify/observe.ts`.json();
for (const [name, events] of Object.entries(traces)) {
  test(`renderer: ${name}`, () => {
    expect(events.at(-1)).toBe(name === "clean" ? "success" : "failure");
    expect(events.filter(event => event.endsWith("Close"))).toEqual(
      events.includes("newPage") ? ["browserClose", "serverClose"] : ["serverClose"],
    );
    expect(events.filter(event => event.endsWith(" files"))).toEqual(name === "clean" ? ["13 files"] : []);
  });
}
