// Run StyleSync's photo detection on a folder of images: node scripts/try-vision.mjs ./my-photos
import fs from "node:fs";
import path from "node:path";
import { analysePhoto, loadVision } from "../src/vision/index.js";

const dir = process.argv[2];
if (!dir) {
  console.log("Usage: node scripts/try-vision.mjs <folder-with-photos>");
  process.exit(1);
}
await loadVision();
for (const f of fs.readdirSync(dir).filter((x) => /\.(jpe?g|png|webp|heic|avif)$/i.test(x))) {
  const { pieces, person, personP, ms } = await analysePhoto(fs.readFileSync(path.join(dir, f)));
  console.log(`\n${f} — ${ms} ms${person ? " · outfit photo" : ""} (person ${Math.round(personP * 100)}%)`);
  for (const p of pieces) {
    const extra = p.watch ? ` · ${p.watch.metal} case, ${p.watch.strapColor} ${p.watch.strap} strap, ${p.watch.dial} dial` : "";
    console.log(`  ${p.sub} (${Math.round(p.confidence * 100)}%) · ${p.colors.map((c) => c.name).join(", ")} · ${p.pattern}${extra}${p.alternatives.length ? ` · or ${p.alternatives.join(" / ")}` : ""}`);
  }
}
