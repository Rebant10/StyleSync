// Renders the StyleSync logo into Android launcher icons and splash screens.
// Run from the repo root after `npx cap add android`:  node scripts/android-assets.mjs
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(path.resolve("server/package.json"));
const sharp = require("sharp");

const res = path.resolve("client/android/app/src/main/res");
const BG = "#07070b";

const gradient = `
  <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#22b8d8"/>
    <stop offset="0.55" stop-color="#8b5cf6"/>
    <stop offset="1" stop-color="#ec4899"/>
  </linearGradient>`;
const shirt = `
  <path d="M11 9.5 L16 7.5 L21 9.5 L25 13 L22.5 16 L21 15 L21 24.5 L11 24.5 L11 15 L9.5 16 L7 13 Z" fill="#0b0a12" opacity="0.9"/>
  <path d="M14 7.9 Q16 11 18 7.9" stroke="url(#g)" stroke-width="1.4" fill="none"/>`;

// Rounded-square tile, as in favicon.svg.
const tile = (shape = "square") => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs>${gradient}</defs>
  ${shape === "circle" ? '<circle cx="16" cy="16" r="16" fill="url(#g)"/>' : '<rect width="32" height="32" rx="9" fill="url(#g)"/>'}
  ${shirt}</svg>`;

// Adaptive-icon foreground: full-bleed gradient (the launcher masks it), glyph inside the 66/108 safe zone.
const foreground = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-6 -6 44 44"><defs>${gradient}</defs>
  <rect x="-6" y="-6" width="44" height="44" fill="url(#g)"/>
  <g transform="translate(16 16) scale(1.3) translate(-16 -16.2)">${shirt}</g></svg>`;

const png = (svg, size) => sharp(Buffer.from(svg), { density: 600 }).resize(size, size).png().toBuffer();

const densities = { mdpi: 1, hdpi: 1.5, xhdpi: 2, xxhdpi: 3, xxxhdpi: 4 };
for (const [d, k] of Object.entries(densities)) {
  const dir = path.join(res, `mipmap-${d}`);
  fs.writeFileSync(path.join(dir, "ic_launcher.png"), await png(tile(), Math.round(48 * k)));
  fs.writeFileSync(path.join(dir, "ic_launcher_round.png"), await png(tile("circle"), Math.round(48 * k)));
  fs.writeFileSync(path.join(dir, "ic_launcher_foreground.png"), await png(foreground, Math.round(108 * k)));
}
fs.writeFileSync(
  path.join(res, "values/ic_launcher_background.xml"),
  `<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">#8B5CF6</color>\n</resources>\n`,
);

const splashes = fs
  .readdirSync(res)
  .filter((d) => d.startsWith("drawable"))
  .map((d) => path.join(res, d, "splash.png"))
  .filter((f) => fs.existsSync(f));
for (const file of splashes) {
  const { width, height } = await sharp(file).metadata();
  const logo = Math.round(Math.min(width, height) * 0.22);
  const logoPng = await png(tile(), logo);
  const out = await sharp({ create: { width, height, channels: 3, background: BG } })
    .composite([{ input: logoPng, left: Math.round((width - logo) / 2), top: Math.round((height - logo) / 2) }])
    .png()
    .toBuffer();
  fs.writeFileSync(file, out);
}
console.log(`Wrote launcher icons for ${Object.keys(densities).length} densities and ${splashes.length} splash screens.`);
