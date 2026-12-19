import { mock } from "bun:test";
import { copyFile, mkdir, mkdtemp, readdir, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";

// Run the real top-level awaits. Record calls, not expected outcomes. Isolate
// the I/O mocks and the module cache in this process, away from the test runner.
const cases = ["clean", "listen", "launch", "newPage", "lightShot", "darkShot", "lateError", "browserClose", "serverClose"];
let scenario: string;
let events: string[];
let captures: number;
let pageError: (error: Error) => void;
const record = (name: string) => {
  events.push(name);
  if (scenario === name) throw new Error(name);
};
mock.module("vite", () => ({createServer: async () => ({
  listen: async () => record("listen"), close: async () => record("serverClose"),
  httpServer: {address: () => ({port: 1234})},
})}));
mock.module("playwright", () => ({chromium: {launch: async () => {
  record("launch");
  return {
    close: async () => record("browserClose"),
    newPage: async () => {
      record("newPage");
      return {
        on: (event: string, callback: typeof pageError) => { if (event === "pageerror") pageError = callback; },
        goto: async () => {}, waitForFunction: async () => {}, evaluate: async () => ({}),
        locator: () => ({screenshot: async (options?: {path?: string}) => {
          captures++;
          if (captures === 6) record("lightShot");
          if (captures === 12) {
            record("darkShot");
            if (scenario === "lateError") {
              events.push("pageerror");
              pageError(new Error(scenario));
            }
          }
          if (options?.path) await Bun.write(options.path, "png");
          return Buffer.from("png");
        }}),
      };
    },
  };
}}}));

const traces: Record<string, string[]> = {};
console.log = () => {}; // The renderer logs each path to stdout.
for (scenario of cases) {
  events = [];
  captures = 0;
  const dir = await mkdtemp(`${tmpdir()}/charts-`);
  try {
    await symlink(`${process.cwd()}/node_modules`, `${dir}/node_modules`, "dir");
    await mkdir(`${dir}/charts`);
    await mkdir(`${dir}/assets`);
    await copyFile("render.ts", `${dir}/charts/render.ts`);
    let outcome = "success";
    try {
      await import(`${dir}/charts/render.ts`);
    } catch (error) {
      if (!(error instanceof Error) || !error.message.includes(scenario)) throw error;
      outcome = "failure";
    }
    const files = await readdir(`${dir}/assets`);
    if (files.length) events.push(`${files.length} files`);
    traces[scenario] = [...events, outcome];
  } finally {
    await rm(dir, {recursive: true});
  }
}
process.stdout.write(JSON.stringify(traces));
