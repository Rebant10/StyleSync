import fs from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import { v2 as cloudinary } from "cloudinary";
import { config } from "../config.js";
import { db, newId } from "../db/index.js";
import { deltaE, nearestColorName, rgbToHex, rgbToLab, normalizeColorName } from "../../../shared/colors.js";
import { SUBS, autoName, subMeta, defaultsForSub, seasonsFor, PERFUME_FAMILIES } from "../../../shared/taxonomy.js";
import { analysePhoto, metalOf, nearestDial, strapColorOf, watchColorsFromCutout } from "../vision/index.js";
import { geminiEnabled, geminiJson } from "./gemini.js";
import { blankPerfume, perfumeFromDetection } from "./perfume.js";

if (config.cloudinaryEnabled) {
  cloudinary.config({
    cloud_name: config.cloudinary.cloudName,
    api_key: config.cloudinary.apiKey,
    api_secret: config.cloudinary.apiSecret,
  });
}

/** Normalise an image (EXIF rotation, max 1000px, webp — transparency kept) and store it locally or on Cloudinary. */
export async function storeImage(buffer, folder = "wardrobe", { keepSize = false } = {}) {
  const processed = keepSize
    ? buffer
    : await sharp(buffer, { failOn: "none" }).rotate().resize(1000, 1000, { fit: "inside", withoutEnlargement: true }).webp({ quality: 82 }).toBuffer();

  if (config.cloudinaryEnabled) {
    const url = await new Promise((resolve, reject) => {
      const stream = cloudinary.uploader.upload_stream({ folder: `stylesync/${folder}`, resource_type: "image" }, (err, result) =>
        err ? reject(err) : resolve(result.secure_url),
      );
      stream.end(processed);
    });
    return { url, buffer: processed, mimeType: "image/webp" };
  }

  const filename = `${folder}-${newId()}.webp`;
  await fs.writeFile(path.join(config.uploadsDir, filename), processed);
  return { url: `/uploads/${filename}`, buffer: processed, mimeType: "image/webp" };
}

export async function readImage(url) {
  if (!url) return null;
  if (url.startsWith("/uploads/")) {
    const file = path.join(config.uploadsDir, path.basename(url));
    return { buffer: await fs.readFile(file), mimeType: "image/webp" };
  }
  if (url.startsWith("data:")) {
    const [meta, data] = url.split(",");
    return { buffer: Buffer.from(data, "base64"), mimeType: meta.slice(5).split(";")[0] };
  }
  const res = await fetch(url, { headers: { "User-Agent": "StyleSync/2.0" }, signal: AbortSignal.timeout(12000) });
  if (!res.ok) throw new Error(`Could not download image (${res.status})`);
  return { buffer: Buffer.from(await res.arrayBuffer()), mimeType: res.headers.get("content-type") || "image/jpeg" };
}

export async function deleteStoredImage(url) {
  if (!url?.startsWith("/uploads/")) return;
  await fs.rm(path.join(config.uploadsDir, path.basename(url)), { force: true });
}

// ─── Colour extraction (works fully offline) ───────────────────────────────────

function kmeans(points, weights, k, iterations = 12) {
  if (points.length <= k) return points.map((p, i) => ({ center: p, weight: weights[i] }));
  const centers = [points[0]];
  while (centers.length < k) {
    let bestIdx = 0;
    let bestD = -1;
    for (let i = 0; i < points.length; i += 3) {
      const d = Math.min(...centers.map((c) => deltaE(c, points[i])));
      if (d > bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    centers.push(points[bestIdx]);
  }
  let assign = new Array(points.length).fill(0);
  for (let it = 0; it < iterations; it++) {
    assign = points.map((p) => {
      let best = 0;
      let bd = Infinity;
      centers.forEach((c, ci) => {
        const d = deltaE(c, p);
        if (d < bd) {
          bd = d;
          best = ci;
        }
      });
      return best;
    });
    for (let ci = 0; ci < k; ci++) {
      let w = 0;
      const sum = [0, 0, 0];
      points.forEach((p, i) => {
        if (assign[i] !== ci) return;
        w += weights[i];
        sum[0] += p[0] * weights[i];
        sum[1] += p[1] * weights[i];
        sum[2] += p[2] * weights[i];
      });
      if (w > 0) centers[ci] = sum.map((s) => s / w);
    }
  }
  return centers.map((center, ci) => ({
    center,
    weight: weights.reduce((acc, w, i) => acc + (assign[i] === ci ? w : 0), 0),
  }));
}

const METAL_COLORS = ["silver", "rose gold", "gunmetal"];

export async function extractColors(buffer, max = 3, { exclude } = {}) {
  const size = 56;
  const { data, info } = await sharp(buffer, { failOn: "none" })
    .rotate()
    .resize(size, size, { fit: "fill" })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const px = [];
  for (let y = 0; y < info.height; y++) {
    for (let x = 0; x < info.width; x++) {
      const i = (y * info.width + x) * 4;
      px.push({ x, y, rgb: [data[i], data[i + 1], data[i + 2]], a: data[i + 3] });
    }
  }

  const border = px.filter((p) => p.a > 128 && (p.x < 3 || p.y < 3 || p.x >= info.width - 3 || p.y >= info.height - 3));
  const median = (arr) => arr.sort((a, b) => a - b)[Math.floor(arr.length / 2)];
  const bgRgb = border.length ? [0, 1, 2].map((c) => median(border.map((p) => p.rgb[c]))) : null;
  const bgLab = bgRgb ? rgbToLab(bgRgb) : null;
  const bgUniform = bgLab ? border.filter((p) => deltaE(rgbToLab(p.rgb), bgLab) < 14).length / border.length > 0.6 : false;

  const cx = info.width / 2;
  const cy = info.height / 2;
  const maxDist = Math.hypot(cx, cy);
  const points = [];
  const weights = [];
  for (const p of px) {
    if (p.a < 128) continue;
    const lab = rgbToLab(p.rgb);
    if (bgUniform && deltaE(lab, bgLab) < 16) continue;
    points.push(lab);
    weights.push(1 - (Math.hypot(p.x - cx, p.y - cy) / maxDist) * 0.6);
  }
  if (points.length < 40) {
    // Product on a plain background with little contrast — fall back to the centre crop.
    px.filter((p) => Math.abs(p.x - cx) < size / 4 && Math.abs(p.y - cy) < size / 4).forEach((p) => {
      points.push(rgbToLab(p.rgb));
      weights.push(1);
    });
  }

  const clusters = kmeans(points, weights, 4).sort((a, b) => b.weight - a.weight);
  const total = clusters.reduce((a, c) => a + c.weight, 0) || 1;
  const out = [];
  for (const c of clusters) {
    const rgb = labToRgb(c.center);
    const [L, a, b] = c.center;
    const chroma = Math.hypot(a, b);
    // White fabric photographed indoors reads as pale grey/blue — treat bright, low-chroma clusters as white.
    const name = L > 84 && chroma < 10 ? (b > 5 ? "off-white" : "white") : nearestColorName(rgb, exclude);
    const share = c.weight / total;
    const existing = out.find((o) => o.name === name);
    if (existing) existing.share += share;
    else out.push({ name, hex: rgbToHex(rgb), share });
  }
  return out
    .sort((a, b) => b.share - a.share)
    .filter((c, i) => i === 0 || c.share >= 0.14)
    .slice(0, max)
    .map((c) => ({ ...c, share: Math.round(c.share * 100) / 100 }));
}

function labToRgb([L, a, b]) {
  const fy = (L + 16) / 116;
  const fx = fy + a / 500;
  const fz = fy - b / 200;
  const inv = (t) => (t ** 3 > 216 / 24389 ? t ** 3 : (116 * t - 16) / (24389 / 27));
  const X = inv(fx) * 0.95047;
  const Y = inv(fy);
  const Z = inv(fz) * 1.08883;
  const lin = [
    X * 3.2404542 - Y * 1.5371385 - Z * 0.4985314,
    -X * 0.969266 + Y * 1.8760108 + Z * 0.041556,
    X * 0.0556434 - Y * 0.2040259 + Z * 1.0572252,
  ];
  return lin.map((c) => {
    const v = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
    return Math.round(Math.max(0, Math.min(1, v)) * 255);
  });
}

// ─── Category heuristics from file names ───────────────────────────────────────

const KEYWORDS = [
  [/perfume|parfum|\bedp\b|fragrance|scent/, "eau de parfum"],
  [/\bedt\b|toilette/, "eau de toilette"],
  [/cologne/, "cologne"],
  [/attar|ittar/, "attar"],
  [/smart ?watch|apple ?watch|galaxy ?watch|fitbit/, "smartwatch"],
  [/chrono/, "chronograph"],
  [/diver|submariner/, "diver watch"],
  [/watch|casio|titan|fossil|timex/, "dress watch"],
  [/graphic/, "graphic tee"],
  [/t-?shirt|\btee\b/, "t-shirt"],
  [/polo/, "polo"],
  [/hoodie/, "hoodie"],
  [/sweatshirt/, "sweatshirt"],
  [/turtle ?neck/, "turtleneck"],
  [/sweater|pullover|jumper/, "sweater"],
  [/kurti/, "kurti"],
  [/kurta/, "kurta"],
  [/blouse/, "blouse"],
  [/linen/, "linen shirt"],
  [/shirt/, "shirt"],
  [/jeans|denim pant/, "jeans"],
  [/chino/, "chinos"],
  [/jogger|track ?pant/, "joggers"],
  [/cargo/, "cargo pants"],
  [/trouser|pant|slacks/, "trousers"],
  [/shorts/, "shorts"],
  [/skirt/, "skirt"],
  [/legging/, "leggings"],
  [/saree|sari/, "saree"],
  [/lehenga/, "lehenga"],
  [/sherwani/, "sherwani"],
  [/jumpsuit/, "jumpsuit"],
  [/dress|gown|frock/, "dress"],
  [/blazer|suit jacket/, "blazer"],
  [/trench/, "trench coat"],
  [/puffer|parka/, "puffer jacket"],
  [/bomber/, "bomber jacket"],
  [/leather jacket/, "leather jacket"],
  [/denim jacket/, "denim jacket"],
  [/cardigan/, "cardigan"],
  [/coat/, "coat"],
  [/jacket/, "jacket"],
  [/sneaker|trainer|nike|adidas|puma/, "sneakers"],
  [/running|sports shoe/, "sports shoes"],
  [/loafer/, "loafers"],
  [/oxford|derby|formal shoe|brogue/, "formal shoes"],
  [/boot/, "boots"],
  [/heel|stiletto/, "heels"],
  [/sandal|slide|chappal/, "sandals"],
  [/jutti|mojari/, "juttis"],
  [/shoe/, "sneakers"],
  [/sunglass|shades/, "sunglasses"],
  [/backpack/, "backpack"],
  [/handbag|purse/, "handbag"],
  [/tote/, "tote bag"],
  [/belt/, "belt"],
  [/\bcap\b|hat/, "cap"],
  [/scarf|stole|dupatta/, "scarf"],
];

export function guessSubFromName(filename) {
  const name = String(filename || "").toLowerCase().replace(/[_.]+/g, " ");
  for (const [re, sub] of KEYWORDS) if (re.test(name)) return sub;
  return null;
}

// ─── Full analysis pipeline: open fashion models → Gemini → local heuristics ───

const SUB_LIST = Object.keys(SUBS);
// Bumped when watch detection improves, so saved watches are measured again once.
const STRAP_VERSION = 3;

async function analyzeWithGemini(image) {
  const prompt = `You are a fashion cataloguing assistant. Analyse the single wardrobe item in this photo.
Return STRICT JSON with this shape:
{
  "sub": one of ${JSON.stringify(SUB_LIST)},
  "color": array of 1-3 colour names of the garment only (ignore the background), most dominant first, simple fashion colour words,
  "pattern": "solid"|"striped"|"checked"|"printed"|"graphic"|"floral"|"denim"|"embroidered",
  "fit": "slim"|"regular"|"relaxed"|"oversized",
  "style": array of up to 3 of ["casual","smart-casual","formal","office","streetwear","minimalist","sporty","party","ethnic","festive","boho","vintage"],
  "brand": brand if clearly visible else "",
  "watch": only for watches: { "strap": "leather"|"metal"|"rubber"|"fabric"|"silicone", "metal": "silver"|"gold"|"rose gold"|"black"|"gunmetal", "strapColor": colour word, "dial": colour word },
  "perfume": only for perfumes/fragrances: { "brand": brand as printed on the bottle or box else "", "name": fragrance name as printed (with EDT/EDP if shown) else "", "top": array of top notes, "heart": array of heart notes, "base": array of base notes (notes only if you recognise this exact fragrance, else empty arrays), "family": one of ${JSON.stringify(PERFUME_FAMILIES.map((f) => f.id))}, "intensity": "light"|"moderate"|"strong" }
}`;
  return geminiJson(prompt, [image]);
}

/** Turn a detected piece into the fields stored on a wardrobe item. */
function itemFields({ sub, colors, pattern, style, fit, brand, watch, perfume, embedding }, analysis) {
  const meta = subMeta(sub);
  const defaults = defaultsForSub(sub);
  const colorNames = [...new Set((colors || []).map((c) => normalizeColorName(c.name || c)).filter(Boolean))].slice(0, 3);
  const item = {
    category: { main: meta.main, sub },
    color: colorNames.length ? colorNames : ["gray"],
    palette: (colors || []).filter((c) => c.hex),
    pattern: pattern || "solid",
    fit: fit || "regular",
    style: [...new Set([...(style || []), ...defaults.style])].slice(0, 3),
    season: defaults.season,
    formality: defaults.formality,
    brand: brand || "",
    watch: meta.main === "watch" ? { strap: "leather", metal: "silver", strapColor: "brown", dial: "white", ...(watch || {}) } : undefined,
    perfume: meta.main === "perfume" ? (perfume ? perfumeFromDetection(perfume, sub) : blankPerfume()) : undefined,
    embedding: embedding || [],
    analysis,
  };
  if (item.perfume) {
    item.season = item.perfume.bestFor.seasons;
    item.brand = item.brand || item.perfume.brand || "";
  }
  item.name = autoName(item);
  if (!item.perfume) item.season = seasonsFor(item).seasons;
  return item;
}

/**
 * Analyse a photo into one or more wardrobe items (an outfit photo of a person is split into its pieces).
 * `memory` holds the user's corrected items so their fixes teach future detections; `gender` is the wearer's.
 */
export async function analyzePhoto(image, filename, { memory = [], gender } = {}) {
  const notes = [];
  if (config.visionModels) {
    try {
      const { pieces, person, ms } = await analysePhoto(image.buffer, { memory, gender });
      if (pieces.length) {
        return Promise.all(
          pieces.map(async (p) => {
            const [cutout, swatch] = await Promise.all([storeImage(p.cutout, "cutout", { keepSize: true }), p.swatch ? storeImage(p.swatch, "swatch", { keepSize: true }) : null]);
            return {
              ...itemFields(p, {
                source: "fashion-siglip",
                confidence: p.confidence,
                alternatives: p.alternatives,
                learned: p.learned,
                fromOutfit: person && pieces.length > 1,
                needsReview: p.confidence < 0.55,
                ...(p.watch && { strapMeasured: STRAP_VERSION }),
                ms,
              }),
              cutoutUrl: cutout.url,
              swatchUrl: swatch?.url || null,
            };
          }),
        );
      }
    } catch (e) {
      console.warn(`[vision] couldn't analyse ${filename || "a photo"}, using the fallback: ${e.message}`);
      notes.push(`vision: ${e.message}`);
    }
  }

  const guessed = guessSubFromName(filename);
  const metallicOk = guessed && ["watch", "accessory"].includes(subMeta(guessed).main);
  const colors = await extractColors(image.buffer, 3, { exclude: metallicOk ? [] : METAL_COLORS }).catch(() => []);
  if (geminiEnabled()) {
    try {
      const ai = await analyzeWithGemini(image);
      const aiSub = String(ai.sub || "").toLowerCase();
      if (SUBS[aiSub] || guessed) {
        const sub = SUBS[aiSub] ? aiSub : guessed;
        return [itemFields({ ...ai, sub, colors: ai.color?.length ? ai.color : colors }, { source: "gemini", needsReview: !SUBS[aiSub], notes })];
      }
    } catch (e) {
      console.warn(`[gemini] couldn't analyse ${filename || "a photo"}: ${e.message}`);
      notes.push(`gemini: ${e.message}`);
    }
  }
  if (guessed) return [itemFields({ sub: guessed, colors }, { source: "file name + colours", needsReview: true, notes })];
  // Nothing could tell what this is. It's stored as a placeholder type, named "<colour> item" and kept out of
  // recommendations until the user picks the real type.
  return [itemFields({ sub: "t-shirt", colors }, { source: "colours only", needsReview: true, unknownType: true, notes })];
}

/**
 * Watches detected by older versions carry a guessed strap colour, and a white dial on a white backdrop was
 * cut away as background. Each is cut out again once from its photo and its strap and dial measured, so the
 * model wears the watch in the photo.
 */
export async function measureOldWatchStraps() {
  const items = await db.clothes.find({ "category.main": "watch", "analysis.source": "fashion-siglip" });
  let n = 0;
  for (const item of items) {
    if (!item.cutoutUrl || !item.watch || (item.analysis?.strapMeasured || 0) >= STRAP_VERSION) continue;
    try {
      const set = { "analysis.strapMeasured": STRAP_VERSION };
      let cutout = (await readImage(item.cutoutUrl)).buffer;
      let metal = item.watch.metal;
      if (item.imageUrl && config.visionModels) {
        const { pieces } = await analysePhoto((await readImage(item.imageUrl)).buffer);
        const again = pieces.find((p) => p.watch);
        if (again) {
          const stored = await storeImage(again.cutout, "cutout", { keepSize: true });
          await deleteStoredImage(item.cutoutUrl).catch(() => {});
          set.cutoutUrl = stored.url;
          cutout = again.cutout;
          metal = again.watch.metal;
        }
      }
      const { parts, colors } = await watchColorsFromCutout(cutout);
      if (metal === item.watch.metal) metal = metalOf(metal, item.watch.strap, parts.finish);
      set.watch = { ...item.watch, metal, ...strapColorOf({ strap: item.watch.strap, metal, parts, colors: item.palette?.length ? item.palette : colors }) };
      if (parts.dial) set.watch.dial = nearestDial(parts.dial.hex);
      if (item.name === autoName(item)) set.name = autoName({ ...item, watch: set.watch });
      await db.clothes.updateOne({ _id: item._id }, { $set: set });
      n++;
    } catch (e) {
      console.warn(`[vision] couldn't measure the strap of "${item.name}": ${e.message}`);
    }
  }
  if (n) console.log(`[vision] cut out ${n} watch${n === 1 ? "" : "es"} again with the dial kept, and measured the strap colour`);
}
