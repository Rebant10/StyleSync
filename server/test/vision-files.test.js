import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const { removeDamagedModelFiles } = await import("../src/vision/index.js");

test("damaged model files are removed so they download again, intact ones are kept", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "stylesync-models-"));
  const write = (rel, body) => {
    const file = path.join(dir, rel);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, body);
    return file;
  };
  const truncatedOnnx = write("onnx-community/ormbg-ONNX/onnx/model.onnx", "half a model");
  const cutJson = write("onnx-community/ormbg-ONNX/preprocessor_config.json", '{ "do_resize": tr');
  const emptyFile = write("Xenova/segformer_b2_clothes/onnx/model.onnx", "");
  const goodJson = write("Xenova/segformer_b2_clothes/config.json", '{ "ok": true }');
  const goodOnnx = write("Marqo/marqo-fashionSigLIP/onnx/vision_model_fp16.onnx", "a whole model");
  const outside = path.join(os.tmpdir(), `stylesync-elsewhere-${process.pid}.onnx`);
  fs.writeFileSync(outside, "not ours");

  const errors = [
    new Error(`Load model from ${truncatedOnnx} failed:Protobuf parsing failed.`),
    new Error(`Load model from ${outside} failed:Protobuf parsing failed.`),
  ];
  const removed = removeDamagedModelFiles(errors, dir);

  assert.deepEqual(new Set(removed), new Set([truncatedOnnx, cutJson, emptyFile]));
  for (const f of removed) assert.equal(fs.existsSync(f), false);
  for (const f of [goodJson, goodOnnx, outside]) assert.equal(fs.existsSync(f), true);
  assert.deepEqual(removeDamagedModelFiles([], dir), []);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.rmSync(outside, { force: true });
});
