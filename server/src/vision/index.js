// In-process fashion vision, all open models running on the CPU via ONNX (downloaded once to data/models):
//   • Xenova/segformer_b2_clothes  — parses people/garments into hat, hair, upper-clothes, pants, dress, shoes, bag…
//   • onnx-community/ormbg-ONNX    — background removal for product shots and flat lays
//   • Marqo/marqo-fashionSigLIP    — fashion-tuned CLIP for type, pattern, style and watch details
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { config } from "../config.js";
import { colorHex, deltaE, hexToRgb, nearestColorName, rgbToHex, rgbToLab } from "../../../shared/colors.js";
import { STYLE_TAGS, SUBS, WATCH_DIALS } from "../../../shared/taxonomy.js";
import { PATTERN_PROMPTS, SCENE_PROMPTS, STYLE_PROMPTS, SUB_PROMPTS, WATCH_PROMPTS } from "./prompts.js";

const SEG_MODEL = "Xenova/segformer_b2_clothes";
const BG_MODEL = "onnx-community/ormbg-ONNX";
const CLIP_MODEL = "Marqo/marqo-fashionSigLIP";
const WORK_SIZE = 768;
// q8 builds of these models give run-to-run different results on CPU, so full/half precision is used.
const DTYPES = { seg: "fp32", bg: "fp32", vision: "fp16", text: "fp16" };
const SHIPPED_BANK = path.join(import.meta.dirname, "label-bank.json");
const TEMP = 100;

const state = { status: config.visionModels ? "idle" : "off", error: null, loadMs: null };
let loading = null;

export const visionStatus = () => ({ ...state });

const unit = (arr) => {
  let n = 0;
  for (const v of arr) n += v * v;
  n = Math.sqrt(n) || 1;
  return Float32Array.from(arr, (v) => v / n);
};
const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

async function embedTexts(tok, textModel, texts) {
  const out = [];
  for (let i = 0; i < texts.length; i += 32) {
    const batch = texts.slice(i, i + 32);
    const { text_embeds } = await textModel(tok(batch, { padding: "max_length", truncation: true }));
    const d = text_embeds.dims[1];
    for (let j = 0; j < batch.length; j++) out.push(unit(text_embeds.data.slice(j * d, (j + 1) * d)));
  }
  return out;
}

async function makeBank(embed, entries) {
  const flat = entries.flatMap(([, prompts]) => prompts);
  const vecs = await embed(flat);
  let k = 0;
  return entries.map(([key, prompts]) => {
    const mean = new Float32Array(vecs[0].length);
    for (let i = 0; i < prompts.length; i++, k++) vecs[k].forEach((v, j) => (mean[j] += v));
    return { key, vec: unit(mean) };
  });
}

const asList = (obj) => Object.entries(obj).map(([k, v]) => [k, Array.isArray(v) ? v : [v]]);
const BANK_SPEC = {
  subs: asList(SUB_PROMPTS),
  scene: asList(SCENE_PROMPTS),
  patterns: asList(PATTERN_PROMPTS),
  styles: asList(STYLE_PROMPTS),
  strap: asList(WATCH_PROMPTS.strap),
  metal: asList(WATCH_PROMPTS.metal),
  dial: asList(WATCH_PROMPTS.dial),
  strapColor: asList(WATCH_PROMPTS.strapColor),
};
const bankHash = () => crypto.createHash("sha1").update(JSON.stringify({ CLIP_MODEL, text: DTYPES.text, BANK_SPEC })).digest("hex").slice(0, 12);

function readBank(file, hash) {
  try {
    const json = JSON.parse(fs.readFileSync(file, "utf8"));
    if (json.hash !== hash) return null;
    return Object.fromEntries(
      Object.entries(json.banks).map(([name, list]) => [name, list.map(({ key, vec }) => ({ key, vec: new Float32Array(new Uint8Array(Buffer.from(vec, "base64")).buffer) }))]),
    );
  } catch {
    return null;
  }
}

/** Text embeddings for every prompt. Shipped pre-computed so users never download the 210 MB text encoder. */
export async function buildLabelBank(t, file = path.join(config.modelsDir, "label-bank.json")) {
  const tok = await t.AutoTokenizer.from_pretrained(CLIP_MODEL);
  const textModel = await t.SiglipTextModel.from_pretrained(CLIP_MODEL, { dtype: DTYPES.text });
  const embed = (texts) => embedTexts(tok, textModel, texts);
  const banks = {};
  for (const [name, entries] of Object.entries(BANK_SPEC)) banks[name] = await makeBank(embed, entries);
  await textModel.dispose?.();
  const out = {
    hash: bankHash(),
    model: CLIP_MODEL,
    banks: Object.fromEntries(Object.entries(banks).map(([n, list]) => [n, list.map(({ key, vec }) => ({ key, vec: Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength).toString("base64") }))])),
  };
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(out));
  return banks;
}

const LOADERS = {
  seg: (t) => t.pipeline("image-segmentation", SEG_MODEL, { dtype: DTYPES.seg }),
  bgModel: (t) => t.AutoModel.from_pretrained(BG_MODEL, { dtype: DTYPES.bg }),
  bgProc: (t) => t.AutoProcessor.from_pretrained(BG_MODEL),
  proc: (t) => t.AutoProcessor.from_pretrained(CLIP_MODEL),
  visModel: (t) => t.SiglipVisionModel.from_pretrained(CLIP_MODEL, { dtype: DTYPES.vision }),
};

const filesIn = (dir) =>
  fs.existsSync(dir) ? fs.readdirSync(dir, { withFileTypes: true }).flatMap((d) => (d.isDirectory() ? filesIn(path.join(dir, d.name)) : [path.join(dir, d.name)])) : [];

/**
 * The model library writes downloads straight into place, so stopping or restarting the server mid-download leaves
 * a truncated file that fails to load on every start. Removes the files the errors name and any unreadable JSON,
 * so the next attempt downloads them again. Returns the removed paths.
 */
export function removeDamagedModelFiles(errors, modelsDir = config.modelsDir) {
  const inside = (file) => {
    const rel = path.relative(modelsDir, file);
    return rel && !rel.startsWith("..") && !path.isAbsolute(rel);
  };
  const damaged = new Set();
  for (const e of errors) {
    const named = /Load model from (.+?) failed/.exec(e?.message || "")?.[1];
    if (named && inside(named) && fs.existsSync(named)) damaged.add(named);
  }
  for (const model of [SEG_MODEL, BG_MODEL, CLIP_MODEL]) {
    for (const file of filesIn(path.join(modelsDir, model))) {
      if (fs.statSync(file).size === 0) damaged.add(file);
      else if (file.endsWith(".json")) {
        try {
          JSON.parse(fs.readFileSync(file, "utf8"));
        } catch {
          damaged.add(file);
        }
      }
    }
  }
  for (const file of damaged) fs.rmSync(file, { force: true });
  return [...damaged];
}

let failedLoads = 0;
// The library keeps its first failed model session for the rest of the process and rethrows it on every later load,
// so after a failure it is imported again as a fresh instance.
async function importTransformers() {
  const t = await import(failedLoads ? `${import.meta.resolve("@huggingface/transformers")}?attempt=${failedLoads}` : "@huggingface/transformers");
  t.env.cacheDir = config.modelsDir;
  return t;
}

async function loadModels() {
  for (let heals = 0; ; heals++) {
    const t = await importTransformers();
    const keys = Object.keys(LOADERS);
    const results = await Promise.allSettled(keys.map((k) => LOADERS[k](t)));
    const errors = results.filter((r) => r.status === "rejected").map((r) => r.reason);
    if (!errors.length) return { t, ...Object.fromEntries(keys.map((k, i) => [k, results[i].value])) };
    failedLoads++;
    await Promise.allSettled(results.map((r) => r.value?.dispose?.()));
    const removed = heals < 3 ? removeDamagedModelFiles(errors) : [];
    if (!removed.length) throw errors[0];
    console.warn(
      `[vision] ${removed.length} model file(s) were damaged, most likely by a download that was cut short — downloading again: ${removed.map((f) => path.relative(config.modelsDir, f)).join(", ")}`,
    );
  }
}

/** Load (and on first run download, ~260 MB) the models. Safe to call repeatedly. */
export function loadVision() {
  if (!config.visionModels) return Promise.resolve(null);
  if (loading) return loading;
  state.status = "loading";
  state.error = null;
  const started = Date.now();
  loading = (async () => {
    const cached = fs.existsSync(path.join(config.modelsDir, SEG_MODEL));
    if (!cached) console.log("[vision] first run: downloading the open fashion models (~450 MB, once) into server/data/models — keep StyleSync running until it says the models are ready");
    const { t, seg, bgModel, bgProc, proc, visModel } = await loadModels();
    const hash = bankHash();
    const banks = readBank(SHIPPED_BANK, hash) || readBank(path.join(config.modelsDir, "label-bank.json"), hash) || (await buildLabelBank(t));
    state.status = "ready";
    state.loadMs = Date.now() - started;
    console.log(`[vision] fashion models ready in ${(state.loadMs / 1000).toFixed(1)}s`);
    return { t, seg, bgModel, bgProc, proc, visModel, banks };
  })().catch((e) => {
    state.status = "error";
    state.error = e.message;
    loading = null;
    console.warn("[vision] could not load models — falling back to basic colour detection:", e.message);
    throw e;
  });
  return loading;
}

// ─── helpers ─────────────────────────────────────────────────────────────────

function rank(bank, emb, keys) {
  const pool = keys ? bank.filter((b) => keys.includes(b.key)) : bank;
  const sims = pool.map((b) => ({ key: b.key, sim: dot(b.vec, emb) }));
  const max = Math.max(...sims.map((s) => s.sim));
  const exps = sims.map((s) => Math.exp((s.sim - max) * TEMP));
  const total = exps.reduce((a, b) => a + b, 0);
  return sims.map((s, i) => ({ ...s, p: exps[i] / total })).sort((a, b) => b.p - a.p);
}

function mixRanks(a, b, wa = 0.5) {
  const byKey = new Map(b.map((x) => [x.key, x]));
  return a.map((x) => ({ key: x.key, p: x.p * wa + (byKey.get(x.key)?.p || 0) * (1 - wa), sim: x.sim })).sort((m, n) => n.p - m.p);
}

async function embedImage(m, image) {
  const { image_embeds } = await m.visModel(await m.proc(image));
  return unit(image_embeds.data);
}

const SEG_GROUPS = {
  upper: ["Upper-clothes"],
  lower: ["Pants", "Skirt"],
  dress: ["Dress"],
  shoes: ["Left-shoe", "Right-shoe"],
  bag: ["Bag"],
  hat: ["Hat"],
  scarf: ["Scarf"],
  belt: ["Belt"],
  sunglasses: ["Sunglasses"],
};
const BODY = ["Face", "Hair", "Left-arm", "Right-arm", "Left-leg", "Right-leg"];
const subsOf = (...mains) => Object.keys(SUB_PROMPTS).filter((s) => mains.includes(SUBS[s]?.main));
const GROUP_CANDIDATES = {
  upper: subsOf("top", "outerwear"),
  lower: subsOf("bottom"),
  dress: [...subsOf("onepiece"), "kurta", "kurti"],
  shoes: subsOf("footwear"),
  bag: ["handbag", "backpack", "tote bag"],
  hat: ["cap"],
  scarf: ["scarf"],
  belt: ["belt"],
  sunglasses: ["sunglasses"],
};
const GARMENT_GROUPS = ["upper", "lower", "dress"];
// Types nearly always worn by women, or by men. For the other they stay as options but are rarely the first guess.
const WORN_BY = {
  female: ["blouse", "crop top", "kurti", "skirt", "midi skirt", "leggings", "palazzo", "dress", "maxi dress", "bodycon dress", "saree", "lehenga", "heels", "flats", "handbag", "earrings"],
  male: ["sherwani", "nehru jacket"],
};

function forWearer(ranking, gender) {
  const unlikely = gender === "male" ? WORN_BY.female : gender === "female" ? WORN_BY.male : null;
  if (!unlikely) return ranking;
  const out = ranking.map((r) => (unlikely.includes(r.key) ? { ...r, p: r.p * 0.1 } : r));
  const total = out.reduce((a, r) => a + r.p, 0) || 1;
  return out.map((r) => ({ ...r, p: r.p / total })).sort((a, b) => b.p - a.p);
}
// Minimum share of the photo a garment needs before an outfit photo is split into it.
const SPLIT_MIN = { upper: 0.04, lower: 0.04, dress: 0.05, shoes: 0.006, bag: 0.015, hat: 0.006, scarf: 0.015 };

function groupForSub(sub) {
  const main = SUBS[sub]?.main;
  if (main === "top" || main === "outerwear") return sub === "kurta" || sub === "kurti" ? ["upper", "dress"] : ["upper"];
  if (main === "bottom") return ["lower"];
  if (main === "onepiece") return ["dress", "upper", "lower"];
  if (main === "footwear") return ["shoes"];
  if (["handbag", "backpack", "tote bag"].includes(sub)) return ["bag"];
  if (sub === "cap") return ["hat"];
  if (sub === "scarf") return ["scarf"];
  if (sub === "belt") return ["belt"];
  if (sub === "sunglasses") return ["sunglasses"];
  return [];
}

function maskArea(mask) {
  let n = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] > 127) n++;
  return n / mask.length;
}

/** Connected patches (8-neighbour) of the pixels `on` accepts, with their pixels, centre and bounds. */
function regions(mask, W, H, on = (v) => v > 127) {
  const seen = new Uint8Array(W * H);
  const stack = new Int32Array(W * H);
  const out = [];
  for (let s = 0; s < W * H; s++) {
    if (seen[s] || !on(mask[s])) continue;
    seen[s] = 1;
    let top = 0;
    stack[top++] = s;
    const px = [];
    let sx = 0;
    let sy = 0;
    let x0 = W;
    let y0 = H;
    let x1 = -1;
    let y1 = -1;
    while (top) {
      const i = stack[--top];
      px.push(i);
      const x = i % W;
      const y = (i - x) / W;
      sx += x;
      sy += y;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= W) continue;
          const j = ny * W + nx;
          if (!seen[j] && on(mask[j])) {
            seen[j] = 1;
            stack[top++] = j;
          }
        }
      }
    }
    out.push({ px, n: px.length, cx: sx / px.length, cy: sy / px.length, x0, y0, x1, y1 });
  }
  return out;
}

/** Fills the enclosed gaps in a mask that `keep(gap)` accepts. Gaps that reach the photo's edge are background. */
function fillHoles(mask, W, H, keep) {
  const out = Uint8Array.from(mask);
  for (const g of regions(mask, W, H, (v) => v <= 127)) {
    if (g.x0 === 0 || g.y0 === 0 || g.x1 === W - 1 || g.y1 === H - 1 || !keep(g)) continue;
    for (const i of g.px) out[i] = 255;
  }
  return out;
}

/** The mask without detached specks: patches under `share` of its biggest one. */
function dropSpecks(mask, W, H, share = 0.08) {
  const parts = regions(mask, W, H);
  const big = Math.max(0, ...parts.map((r) => r.n));
  const out = Uint8Array.from(mask);
  for (const r of parts) if (r.n < share * big) for (const i of r.px) out[i] = 0;
  return out;
}

function meanLab(rgb, px) {
  const s = [0, 0, 0];
  for (const i of px) for (let c = 0; c < 3; c++) s[c] += rgb[i * 3 + c];
  return rgbToLab(s.map((v) => v / (px.length || 1)));
}

/** Rows below which `share` of a mask's pixels lie. */
function rowQuantiles(mask, W, H, shares) {
  const rows = new Uint32Array(H);
  let n = 0;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] > 127) {
      rows[(i / W) | 0]++;
      n++;
    }
  }
  if (!n) return null;
  return shares.map((share) => {
    let acc = 0;
    for (let y = 0; y < H; y++) if ((acc += rows[y]) >= share * n) return y;
    return H - 1;
  });
}

/**
 * The garment parser sometimes labels bits of dark trousers (pockets, straps, folds) as a top, or a bit of a top
 * as trousers. A separate patch of one that is mostly hemmed in by the other, in the other's colour, belongs to it.
 * A real top meets the trousers only along the waist.
 */
function relabelStrays(rgb, W, H, upper, lower) {
  const pixelsOf = (mask) => mask.reduce((acc, v, i) => (v > 127 && acc.push(i), acc), []);
  const move = (from, to) => {
    if (!rowQuantiles(to, W, H, [0.5])) return;
    const target = meanLab(rgb, pixelsOf(to));
    const own = regions(from, W, H);
    const total = own.reduce((a, r) => a + r.n, 0);
    for (const r of own) {
      // The garment's own body stays; only strays move.
      if (r.n > 0.6 * total) continue;
      let touch = 0;
      let edge = 0;
      for (const i of r.px) {
        const x = i % W;
        for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, i - W, i + W]) {
          if (j < 0 || j >= W * H) {
            edge++;
            continue;
          }
          if (from[j] > 127) continue;
          edge++;
          if (to[j] > 127) touch++;
        }
      }
      if (touch < 0.4 * edge || deltaE(meanLab(rgb, r.px), target) >= 20) continue;
      for (const i of r.px) [to[i], from[i]] = [255, 0];
    }
  };
  move(upper, lower);
  move(lower, upper);
}

function bboxOf(mask, W, H, pad = 0.05) {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (mask[y * W + x] > 127) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < 0) return { left: 0, top: 0, width: W, height: H };
  const px = Math.round((x1 - x0) * pad) + 2;
  const py = Math.round((y1 - y0) * pad) + 2;
  const left = Math.max(0, x0 - px);
  const top = Math.max(0, y0 - py);
  return { left, top, width: Math.min(W, x1 + px + 1) - left, height: Math.min(H, y1 + py + 1) - top };
}

/** A mask's bounds grown by `pad` of its longer side on every side, kept inside the photo. */
function contextBox(mask, W, H, pad) {
  const b = bboxOf(mask, W, H, 0);
  const grow = Math.round(Math.max(b.width, b.height) * pad);
  const left = Math.max(0, b.left - grow);
  const top = Math.max(0, b.top - grow);
  return { left, top, width: Math.min(W, b.left + b.width + grow) - left, height: Math.min(H, b.top + b.height + grow) - top };
}

/**
 * A clean fabric swatch for the 3D model's texture: a patch about the size of the tile the model repeats
 * (~12 cm), inside the mask, taken beside the most interior point rather than on it, where plackets run.
 */
function swatchBox(mask, W, H, box) {
  const I = new Uint32Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let row = 0;
    for (let x = 0; x < W; x++) {
      row += mask[y * W + x] > 127 ? 1 : 0;
      I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + row;
    }
  }
  const sum = (x, y, s) => I[(y + s) * (W + 1) + x + s] - I[y * (W + 1) + x + s] - I[(y + s) * (W + 1) + x] + I[y * (W + 1) + x];
  let best = null;
  const step = Math.max(4, Math.round(Math.min(box.width, box.height) / 40));
  for (let cy = box.top; cy < box.top + box.height; cy += step) {
    for (let cx = box.left; cx < box.left + box.width; cx += step) {
      let lo = best ? best.s : 6;
      let hi = Math.min(box.width, box.height);
      const fits = (s) => {
        const x = Math.round(cx - s / 2);
        const y = Math.round(cy - s / 2);
        if (x < 0 || y < 0 || x + s > W || y + s > H) return false;
        return sum(x, y, s) >= s * s * 0.97;
      };
      if (!fits(lo)) continue;
      while (hi - lo > 2) {
        const mid = Math.floor((lo + hi) / 2);
        if (fits(mid)) lo = mid;
        else hi = mid;
      }
      if (!best || lo > best.s) best = { s: lo, x: Math.round(cx - lo / 2), y: Math.round(cy - lo / 2) };
    }
  }
  if (!best || best.s < 24) return null;
  const s = Math.max(24, Math.round(best.s * 0.3));
  const mx = best.x + best.s / 2;
  const my = best.y + best.s / 2;
  for (const dx of [-0.3, 0.3, 0]) {
    const x = Math.round(mx + dx * best.s - s / 2);
    const y = Math.round(my - s / 2);
    if (x >= 0 && y >= 0 && x + s <= W && y + s <= H && sum(x, y, s) >= s * s * 0.97) return { left: x, top: y, width: s, height: s };
  }
  return null;
}

function kmeans(points, k, iterations = 10) {
  if (points.length <= k) return points.map((p) => ({ center: p, count: 1 }));
  const centers = [points[Math.floor(points.length / 2)]];
  while (centers.length < k) {
    let bestIdx = 0;
    let bestD = -1;
    for (let i = 0; i < points.length; i += 5) {
      let d = Infinity;
      for (const c of centers) d = Math.min(d, deltaE(c, points[i]));
      if (d > bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    centers.push(points[bestIdx]);
  }
  const assign = new Uint8Array(points.length);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < points.length; i++) {
      let bd = Infinity;
      for (let c = 0; c < k; c++) {
        const d = deltaE(centers[c], points[i]);
        if (d < bd) {
          bd = d;
          assign[i] = c;
        }
      }
    }
    for (let c = 0; c < k; c++) {
      const s = [0, 0, 0];
      let n = 0;
      for (let i = 0; i < points.length; i++) {
        if (assign[i] !== c) continue;
        s[0] += points[i][0];
        s[1] += points[i][1];
        s[2] += points[i][2];
        n++;
      }
      if (n) centers[c] = s.map((v) => v / n);
    }
  }
  const counts = new Array(k).fill(0);
  for (const a of assign) counts[a]++;
  return centers.map((center, c) => ({ center, count: counts[c] }));
}

function labToRgb([L, a, b]) {
  const fy = (L + 16) / 116;
  const fx = fy + a / 500;
  const fz = fy - b / 200;
  const inv = (t) => (t ** 3 > 216 / 24389 ? t ** 3 : (116 * t - 16) / (24389 / 27));
  const X = inv(fx) * 0.95047;
  const Y = inv(fy);
  const Z = inv(fz) * 1.08883;
  const lin = [X * 3.2404542 - Y * 1.5371385 - Z * 0.4985314, -X * 0.969266 + Y * 1.8760108 + Z * 0.041556, X * 0.0556434 - Y * 0.2040259 + Z * 1.0572252];
  return lin.map((c) => Math.round(Math.max(0, Math.min(1, c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)) * 255));
}

/** Garment colours from masked pixels only. Shadows and highlights of one fabric are merged into a single colour. */
export function paletteFromPixels(rgb, mask, W, H, max = 3, exclude = null) {
  const points = [];
  const stride = Math.max(1, Math.floor(Math.sqrt((W * H) / 9000)));
  for (let y = 0; y < H; y += stride) {
    for (let x = 0; x < W; x += stride) {
      const i = y * W + x;
      if (mask && mask[i] < 160) continue;
      points.push(rgbToLab([rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]));
    }
  }
  if (points.length < 30) return [];
  const clusters = kmeans(points, 5).filter((c) => c.count > 0);
  const total = clusters.reduce((a, c) => a + c.count, 0);
  // Merge clusters that differ mostly in lightness (the same fabric in light and shadow).
  clusters.sort((a, b) => b.count - a.count);
  const merged = [];
  for (const c of clusters) {
    const [L, a, b] = c.center;
    const chroma = Math.hypot(a, b);
    const host = merged.find((m) => {
      const [mL, ma, mb] = m.center;
      const mChroma = Math.hypot(ma, mb);
      const hueGap = Math.hypot(a - ma, b - mb);
      const bothGrey = chroma < 8 && mChroma < 8;
      return (bothGrey ? Math.abs(L - mL) < 26 : hueGap < Math.max(9, 0.35 * Math.max(chroma, mChroma))) && Math.abs(L - mL) < 32;
    });
    if (host) host.count += c.count;
    else merged.push({ center: c.center, count: c.count });
  }
  const out = [];
  for (const c of merged) {
    const [L, a, b] = c.center;
    const chroma = Math.hypot(a, b);
    const rgbC = labToRgb(c.center);
    const name = L > 84 && chroma < 10 ? (b > 5 ? "off-white" : "white") : nearestColorName(rgbC, exclude);
    const share = c.count / total;
    const existing = out.find((o) => o.name === name);
    if (existing) existing.share += share;
    else out.push({ name, hex: rgbToHex(rgbC), share });
  }
  return out
    .sort((x, y) => y.share - x.share)
    .filter((c, i) => i === 0 || c.share >= 0.15)
    .slice(0, max)
    .map((c) => ({ ...c, share: Math.round(c.share * 100) / 100 }));
}

const METAL_NAMES = ["silver", "gold", "rose gold", "gunmetal"];
const labOf = (hex) => rgbToLab(hexToRgb(hex));

/**
 * A watch's dial and strap colours from its pixels. The dial is the widest part along the strap (or the
 * middle of a face-on shot); the strap is what's left beyond the case at either end. A colour seen at
 * both ends wins, so a scrap of background stuck to one end doesn't become the strap.
 */
export function watchParts(rgb, mask, W, H, box) {
  const vertical = box.height >= box.width;
  const len = vertical ? box.height : box.width;
  const across = vertical ? box.width : box.height;
  const at = (k, q) => (vertical ? (box.top + k) * W + box.left + q : (box.top + q) * W + box.left + k);
  const runs = [];
  for (let k = 0; k < len; k++) {
    let lo = -1;
    let hi = -1;
    for (let q = 0; q < across; q++) {
      if (mask[at(k, q)] < 160) continue;
      if (lo < 0) lo = q;
      hi = q + 1;
    }
    runs.push(lo < 0 ? null : [lo, hi]);
  }
  const size = runs.map((r) => (r ? r[1] - r[0] : 0));
  const sm = size.map((_, i) => {
    let s = 0;
    let c = 0;
    for (let k = Math.max(0, i - 3); k <= Math.min(len - 1, i + 3); k++, c++) s += size[k];
    return s / c;
  });
  const elongated = len > across * 1.3;
  let center = len / 2;
  let mid = across / 2;
  let caseR = Math.min(len, across) * 0.45;
  if (elongated) {
    let best = Math.floor(len * 0.15);
    for (let i = best; i < Math.ceil(len * 0.85); i++) if (sm[i] > sm[best]) best = i;
    if (runs[best] && sm[best] > 6) [center, mid, caseR] = [best, (runs[best][0] + runs[best][1]) / 2, sm[best] / 2];
  }
  const dialMask = new Uint8Array(W * H);
  const endMasks = [new Uint8Array(W * H), new Uint8Array(W * H)];
  const endCount = [0, 0];
  let total = 0;
  const caseL = [];
  const bandL = [];
  for (let k = 0; k < len; k++) {
    for (let q = 0; q < across; q++) {
      const i = at(k, q);
      if (mask[i] < 160) continue;
      total++;
      const r = Math.hypot(k - center, q - mid);
      if (r < caseR * 0.55) dialMask[i] = 255;
      if (r >= caseR * 0.75) {
        const L = rgbToLab([rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]])[0];
        bandL.push(L);
        if (r <= caseR * 1.2) caseL.push(L);
      }
      // The strap is a band as wide as the case along the watch's axis; it's most reliable right next to the case.
      const along = Math.abs(k - center);
      if (elongated && along > caseR * 1.25 && along < caseR * 2.4 && Math.abs(q - mid) < caseR * 0.6) {
        const e = k < center ? 0 : 1;
        endMasks[e][i] = 255;
        endCount[e]++;
      }
    }
  }
  const dial = paletteFromPixels(rgb, dialMask, W, H, 1)[0] || null;
  const ends = endMasks.map((m, e) => (endCount[e] >= Math.max(40, total * 0.01) ? paletteFromPixels(rgb, m, W, H, 2, METAL_NAMES) : []));
  let strap = null;
  let bestScore = 0;
  for (const a of ends[0]) {
    for (const b of ends[1]) {
      if (deltaE(labOf(a.hex), labOf(b.hex)) < 18 && a.share + b.share > bestScore) {
        bestScore = a.share + b.share;
        const wa = a.share / (a.share + b.share);
        const mix = hexToRgb(a.hex).map((v, c) => Math.round(v * wa + hexToRgb(b.hex)[c] * (1 - wa)));
        strap = { name: nearestColorName(mix, METAL_NAMES), hex: rgbToHex(mix) };
      }
    }
  }
  if (!strap) strap = [ends[0][0], ends[1][0]].filter(Boolean).sort((a, b) => b.share - a.share)[0] || null;
  const face = vertical ? { x: box.left + mid, y: box.top + center, r: caseR } : { x: box.left + center, y: box.top + mid, r: caseR };
  return { dial, strap: strap && { name: strap.name, hex: strap.hex }, face, finish: { case: highlightsOf(caseL), band: highlightsOf(bandL) } };
}

/** How bright the shine on a stretch of metal gets: polished steel or gold always catches some light, black metal hardly any. */
function highlightsOf(Ls) {
  if (Ls.length < 200) return null;
  Ls.sort((a, b) => a - b);
  return { p90: Math.round(Ls[Math.floor(Ls.length * 0.9)]), bright: Math.round((Ls.filter((L) => L > 62).length / Ls.length) * 100) / 100 };
}

/**
 * The case metal. The zero-shot model reads a dark watch on a dark backdrop as silver or a mid grey, so its
 * guess gives way when the case (and the bracelet, for a metal strap) shows no polished highlights at all,
 * or plenty of them where it said black.
 */
export function metalOf(metal, strap, finish) {
  const f = strap === "metal" ? finish?.band : finish?.case;
  if (!f) return metal;
  if (f.p90 < 40) return "black";
  if (f.p90 < 56) return metal === "black" || metal === "gunmetal" ? "black" : "gunmetal";
  if ((metal === "black" || metal === "gunmetal") && f.p90 > 80 && f.bright > 0.35) return "silver";
  return metal;
}

/**
 * The strap colour for a watch: measured from the strap itself when the photo shows it, otherwise the
 * item's own colour that isn't the dial or the case, otherwise the usual colour for that kind of strap.
 */
export function strapColorOf({ strap, metal, parts, colors = [] }) {
  if (strap === "metal") return { strapColor: metal, strapHex: null };
  if (parts?.strap) return { strapColor: parts.strap.name, strapHex: parts.strap.hex };
  const dialLab = parts?.dial?.hex ? labOf(parts.dial.hex) : null;
  const other = colors.find((c) => c?.hex && !METAL_NAMES.includes(c.name) && !(dialLab && deltaE(labOf(c.hex), dialLab) < 15));
  if (other) return { strapColor: other.name, strapHex: other.hex };
  return { strapColor: strap === "leather" ? "brown" : "black", strapHex: null };
}

/** The dial colour the item form offers that's closest to the measured one. */
export const nearestDial = (hex) => WATCH_DIALS.map((n) => [n, deltaE(labOf(colorHex(n)), labOf(hex))]).sort((a, b) => a[1] - b[1])[0][0];

/** Dial and strap colours from a saved cut-out (alpha is the item mask), for items detected before strap colours were measured. */
export async function watchColorsFromCutout(buffer) {
  const { data, info } = await sharp(buffer, { failOn: "none" }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;
  const rgb = Buffer.alloc(W * H * 3);
  const mask = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    rgb[i * 3] = data[i * 4];
    rgb[i * 3 + 1] = data[i * 4 + 1];
    rgb[i * 3 + 2] = data[i * 4 + 2];
    mask[i] = data[i * 4 + 3];
  }
  const box = bboxOf(mask, W, H, 0);
  const parts = watchParts(rgb, mask, W, H, box);
  const colors = paletteFromPixels(rgb, mask, W, H, 3);
  return { parts, colors };
}

// ─── pipeline ────────────────────────────────────────────────────────────────

async function analyse(buffer, { memory = [], gender } = {}) {
  const m = await loadVision();
  const started = Date.now();
  const { data: rgb, info } = await sharp(buffer, { failOn: "none" })
    .rotate()
    .removeAlpha()
    .resize(WORK_SIZE, WORK_SIZE, { fit: "inside", withoutEnlargement: true })
    .raw()
    .toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;
  const image = new m.t.RawImage(new Uint8ClampedArray(rgb.buffer, rgb.byteOffset, rgb.length), W, H, 3);

  const [parts, fg, whole] = await Promise.all([
    m.seg(image),
    (async () => {
      const { pixel_values } = await m.bgProc(image);
      const out = await m.bgModel({ pixel_values });
      const tensor = Object.values(out)[0];
      const [, , h, w] = tensor.dims;
      const u8 = Buffer.alloc(w * h);
      for (let i = 0; i < u8.length; i++) u8[i] = Math.round(Math.max(0, Math.min(1, tensor.data[i])) * 255);
      const { data, info: mi } = await sharp(u8, { raw: { width: w, height: h, channels: 1 } })
        .resize(W, H, { fit: "fill" })
        .extractChannel(0)
        .raw()
        .toBuffer({ resolveWithObject: true });
      if (mi.channels === 1) return data;
      return Uint8Array.from({ length: W * H }, (_, i) => data[i * mi.channels]);
    })(),
    embedImage(m, image),
  ]);

  const seg = Object.fromEntries(parts.map((p) => [p.label, p.mask.data]));
  const area = (labels) => labels.reduce((a, l) => a + (seg[l] ? maskArea(seg[l]) : 0), 0);
  const union = (labels) => {
    const out = new Uint8Array(W * H);
    for (const l of labels) {
      const mk = seg[l];
      if (!mk) continue;
      for (let i = 0; i < out.length; i++) if (mk[i] > 127) out[i] = 255;
    }
    return out;
  };
  const refine = (mask) => {
    // Seg masks are blocky at the edges; trim them with the soft background-removal matte when the two agree.
    let inter = 0;
    let n = 0;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] > 127) {
        n++;
        if (fg[i] > 127) inter++;
      }
    }
    if (!n || inter / n < 0.6) return mask;
    const out = new Uint8Array(mask.length);
    for (let i = 0; i < mask.length; i++) out[i] = mask[i] > 127 ? fg[i] : 0;
    return out;
  };
  const foreground = () => {
    const body = union(BODY);
    const out = new Uint8Array(W * H);
    for (let i = 0; i < out.length; i++) out[i] = body[i] > 127 ? 0 : fg[i];
    return maskArea(out) > 0.01 ? out : maskArea(fg) > 0.01 ? Uint8Array.from(fg) : new Uint8Array(W * H).fill(255);
  };

  const segPerson = area(["Face"]) > 0.004 || area(["Left-arm", "Right-arm", "Left-leg", "Right-leg"]) > 0.03;
  const personP = rank(m.banks.scene, whole)
    .filter((s) => s.key.startsWith("person"))
    .reduce((a, s) => a + s.p, 0);
  const person = personP > 0.6 || (segPerson && personP > 0.3);
  const groupMasks = Object.fromEntries(Object.entries(SEG_GROUPS).map(([g, labels]) => [g, union(labels)]));
  relabelStrays(rgb, W, H, groupMasks.upper, groupMasks.lower);
  const groupArea = (g) => maskArea(groupMasks[g]);
  const wholeRank = forWearer(rank(m.banks.subs, whole), gender);
  let plan = [];
  const head = area(["Face", "Hair"]) > 0.003;
  // The minimum areas are for a person filling a good part of the frame; someone photographed head to toe from
  // further away still wears shoes that big for their size.
  const scale = person ? Math.max(0.35, Math.min(1, (1 - area(["Background"])) / 0.35)) : 1;
  for (const [g, min] of Object.entries(SPLIT_MIN)) {
    if ((g === "hat" || g === "sunglasses") && !head) continue;
    const a = groupArea(g);
    if (a >= min * scale) plan.push({ group: g, area: a });
  }
  plan.sort((a, b) => b.area - a.area);
  // A strip of a top or trousers cut off by the top or bottom of the photo isn't an item to add; the photo is of the other piece.
  const garments = plan.filter((s) => GARMENT_GROUPS.includes(s.group));
  const mainArea = garments[0]?.area || 0;
  const sliver = (s) => {
    if (!GARMENT_GROUPS.includes(s.group) || s.area === mainArea) return false;
    const b = bboxOf(groupMasks[s.group], W, H, 0);
    const cut = b.top <= 1 || b.top + b.height >= H - 1;
    return cut && (s.area < 0.3 * mainArea || b.height < 0.2 * H);
  };
  const kept = plan.filter((s) => !sliver(s));
  if (person) plan = kept.length === 1 && plan.length > 1 ? [{ ...kept[0], single: true }] : kept;
  // Nobody's wearing these, but the parser can still find several pieces (a mannequin, an outfit laid out on a
  // bed, legs in trousers and shoes). It also calls a hanging shirt a dress, so each piece has to look like its
  // kind of item on its own as well, or the photo is one product.
  else plan = kept.length >= 2 ? kept.map((s) => ({ ...s, check: true })) : [];
  const single = () => {
    const groups = groupForSub(wholeRank[0].key);
    const g = groups.find((x) => groupArea(x) >= (SPLIT_MIN[x] ?? 0.01) * 0.5);
    return { group: g || null, single: true };
  };
  if (plan.length < 2 && !plan[0]?.single) plan = [single()];

  const cut = async (step) => {
    let mask;
    if (!step.group) mask = foreground();
    else if (person) mask = refine(groupMasks[step.group]);
    else if (step.check) mask = refine(dropSpecks(groupMasks[step.group], W, H));
    else {
      // Product shots and flat lays: the garment parser is trained on people, so trust the cut-out matte unless both agree.
      const segMask = groupMasks[step.group];
      const fgMask = foreground();
      mask = maskArea(segMask) >= 0.6 * maskArea(fgMask) ? refine(segMask) : fgMask;
    }
    if (!person) {
      // The matte is unsure inside shiny or dark products (a watch reads half see-through); only the edges should be soft.
      mask = mask.map((v) => Math.max(0, Math.min(255, (v - 64) * 2)));
      // It also leaves pin-holes where the item matches the backdrop; a product shot's item has none.
      const total = maskArea(mask) * W * H;
      mask = fillHoles(mask, W, H, (g) => g.n < 0.004 * total);
    }
    const box = bboxOf(mask, W, H);
    const onWhite = Buffer.alloc(W * H * 3);
    for (let i = 0; i < W * H; i++) {
      const a = mask[i];
      for (let c = 0; c < 3; c++) onWhite[i * 3 + c] = Math.round((rgb[i * 3 + c] * a + 255 * (255 - a)) / 255);
    }
    // Worn shoes cut out onto white are a few small blobs that read as sandals or heels; with the floor and the
    // trouser hems around them they read as what they are.
    const shoesInPhoto = (person || step.check) && step.group === "shoes";
    const crop = shoesInPhoto
      ? await sharp(rgb, { raw: { width: W, height: H, channels: 3 } }).extract(contextBox(mask, W, H, 0.3)).raw().toBuffer({ resolveWithObject: true })
      : await sharp(onWhite, { raw: { width: W, height: H, channels: 3 } }).extract(box).raw().toBuffer({ resolveWithObject: true });
    const cropImage = new m.t.RawImage(new Uint8ClampedArray(crop.data.buffer, crop.data.byteOffset, crop.data.length), crop.info.width, crop.info.height, 3);
    const emb = await embedImage(m, cropImage);

    const candidates = step.group ? GROUP_CANDIDATES[step.group] : null;
    if (step.check && rank(m.banks.subs, emb).reduce((a, r) => a + (candidates.includes(r.key) ? r.p : 0), 0) < 0.5) return null;
    const cutRank = rank(m.banks.subs, emb, candidates);
    // The cut-out alone loses context (dark trousers on white look like shorts), so the whole photo, limited to
    // this garment's possible types, gets a say too. The shoes' crop already has its context.
    let ranking = shoesInPhoto ? cutRank : mixRanks(cutRank, rank(m.banks.subs, whole, candidates), step.single ? 0.6 : 0.7);
    ranking = forWearer(ranking, gender);
    // Shorts leave bare legs below them; if the parser sees almost no legs, they're full-length trousers.
    if (person && step.group === "lower" && ranking[0].key === "shorts" && area(["Left-leg", "Right-leg"]) < 0.25 * step.area) {
      ranking = ranking.filter((r) => r.key !== "shorts");
      const total = ranking.reduce((a, r) => a + r.p, 0) || 1;
      ranking = ranking.map((r) => ({ ...r, p: r.p / total }));
    }

    let learned = null;
    for (const mem of memory) {
      if (!mem.embedding?.length || mem.embedding.length !== emb.length) continue;
      const sim = dot(emb, mem.embedding);
      if (sim > 0.9 && (!learned || sim > learned.sim) && (!candidates || candidates.includes(mem.sub))) learned = { sub: mem.sub, sim };
    }
    if (learned) ranking = [{ key: learned.sub, p: Math.max(0.9, ranking.find((r) => r.key === learned.sub)?.p || 0) }, ...ranking.filter((r) => r.key !== learned.sub)];

    const sub = ranking[0].key;
    const main = SUBS[sub].main;
    if (main === "watch") {
      // A white dial on a white backdrop is cut away with the background; the gap inside the case is the dial.
      const { face } = watchParts(rgb, mask, W, H, box);
      mask = fillHoles(mask, W, H, (g) => Math.hypot(g.cx - face.x, g.cy - face.y) < face.r * 0.6 && g.n < Math.PI * face.r * face.r * 1.1);
    }
    const garment = ["top", "bottom", "onepiece", "outerwear"].includes(main);
    const denim = ["jeans", "denim jacket"].includes(sub);
    const metallic = ["watch", "accessory", "perfume"].includes(main);
    const exclude = [...(denim ? [] : ["denim", "light denim"]), ...(metallic ? [] : ["silver", "rose gold", "gunmetal"])];
    const colors = paletteFromPixels(rgb, mask, W, H, 3, exclude).map((c) =>
      denim && ["navy", "blue", "royal blue", "sky blue", "charcoal", "light gray"].includes(c.name) ? { ...c, name: c.name === "sky blue" || c.name === "light gray" ? "light denim" : "denim" } : c,
    );

    let pattern = "solid";
    if (garment) {
      // Straps, pockets and seams on trousers read as a "graphic"; prints on trousers are florals or all-overs.
      const pr = rank(m.banks.patterns, emb).filter((r) => main !== "bottom" || r.key !== "graphic");
      if (pr[0].key !== "solid" && pr[0].p > 0.45) pattern = pr[0].key;
      if (denim && pattern === "solid") pattern = "denim";
    }
    const style = garment
      ? rank(m.banks.styles, emb)
          .filter((s) => s.p > 0.18)
          .slice(0, 2)
          .map((s) => s.key)
          .filter((s) => STYLE_TAGS.includes(s))
      : [];

    let watch;
    if (main === "watch") {
      const strap = rank(m.banks.strap, emb)[0].key;
      // Colours come from the pixels, like the item's own colours; the zero-shot model only says what things are.
      const parts = watchParts(rgb, mask, W, H, box);
      const metal = metalOf(rank(m.banks.metal, emb)[0].key, strap, parts.finish);
      const dial = parts.dial ? nearestDial(parts.dial.hex) : rank(m.banks.dial, emb)[0].key;
      watch = { strap, metal, dial, ...strapColorOf({ strap, metal, parts, colors }) };
    }

    const rgba = Buffer.alloc(W * H * 4);
    for (let i = 0; i < W * H; i++) {
      rgba[i * 4] = rgb[i * 3];
      rgba[i * 4 + 1] = rgb[i * 3 + 1];
      rgba[i * 4 + 2] = rgb[i * 3 + 2];
      rgba[i * 4 + 3] = mask[i];
    }
    const cutout = await sharp(rgba, { raw: { width: W, height: H, channels: 4 } })
      .extract(box)
      .webp({ quality: 86, alphaQuality: 90 })
      .toBuffer();
    const sw = garment ? swatchBox(mask, W, H, box) : null;
    const swatch = sw ? await sharp(rgb, { raw: { width: W, height: H, channels: 3 } }).extract(sw).resize(256, 256).webp({ quality: 84 }).toBuffer() : null;

    return {
      sub,
      confidence: Math.round(ranking[0].p * 100) / 100,
      alternatives: ranking.slice(1, 4).filter((r) => r.p > 0.06).map((r) => r.key),
      learned: Boolean(learned),
      group: step.group,
      area: Math.round(maskArea(mask) * 1000) / 1000,
      colors,
      pattern,
      style,
      watch,
      embedding: Array.from(emb, (v) => Math.round(v * 1e4) / 1e4),
      cutout,
      swatch,
    };
  };

  let pieces = [];
  for (const step of plan.slice(0, 4)) {
    const piece = await cut(step);
    if (piece) pieces.push(piece);
  }
  if (plan[0].check && pieces.length < 2) pieces = [await cut(single())];

  // Outfit photos: keep the biggest pieces first and drop accidental duplicates of the same type.
  const seen = new Set();
  const unique = pieces.filter((p) => (seen.has(p.sub) ? false : seen.add(p.sub)));
  return { pieces: unique, person, personP: Math.round(personP * 100) / 100, ms: Date.now() - started };
}

let chain = Promise.resolve();
/** Analyse one photo. Calls are queued so concurrent uploads don't multiply memory use. */
export function analysePhoto(buffer, opts) {
  const run = chain.then(() => analyse(buffer, opts));
  chain = run.catch(() => {});
  return run;
}
