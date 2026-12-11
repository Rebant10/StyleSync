// Re-generate src/vision/label-bank.json after editing src/vision/prompts.js: node scripts/build-label-bank.mjs
import path from "node:path";
import { config } from "../src/config.js";
import { buildLabelBank } from "../src/vision/index.js";

const t = await import("@huggingface/transformers");
t.env.cacheDir = config.modelsDir;
await buildLabelBank(t, path.resolve(import.meta.dirname, "../src/vision/label-bank.json"));
console.log("label-bank.json updated");
