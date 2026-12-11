// Builds the Android app (debug APK) and copies it to ./StyleSync-Android.apk.
// Needs Android Studio (or the Android SDK + JDK 21). Run from the repo root:  npm run android
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const client = path.join(root, "client");
const android = path.join(client, "android");
const win = process.platform === "win32";
const home = os.homedir();

const fail = (msg) => {
  console.error(`\n✖ ${msg}\n`);
  process.exit(1);
};

function run(cmd, args, cwd, env = process.env) {
  console.log(`\n› ${cmd} ${args.join(" ")}`);
  const r = spawnSync(cmd, args, { cwd, env, stdio: "inherit", shell: win });
  if (r.status !== 0) fail(`"${cmd} ${args.join(" ")}" failed — see the messages above.`);
}

const firstExisting = (paths) => paths.filter(Boolean).find((p) => fs.existsSync(p));

const sdk = firstExisting([
  process.env.ANDROID_HOME,
  process.env.ANDROID_SDK_ROOT,
  win && process.env.LOCALAPPDATA && path.join(process.env.LOCALAPPDATA, "Android", "Sdk"),
  path.join(home, "Library", "Android", "sdk"),
  path.join(home, "Android", "Sdk"),
  path.join(home, "android-sdk"),
]);
const localProps = path.join(android, "local.properties");
if (!sdk && !fs.existsSync(localProps)) {
  fail(
    "Couldn't find the Android SDK. Install Android Studio from https://developer.android.com/studio, open it once so it " +
      "downloads the SDK, then run this again. (Or set ANDROID_HOME to your SDK folder.)",
  );
}

const env = { ...process.env };
if (sdk) {
  env.ANDROID_HOME = sdk;
  // Gradle reads the SDK location from here; backslashes must be escaped in .properties files.
  fs.writeFileSync(localProps, `sdk.dir=${sdk.replace(/\\/g, "\\\\").replace(/:/g, "\\:")}\n`);
}

// Gradle needs Java 21. Android Studio ships one ("jbr"), so use it when JAVA_HOME isn't set.
if (!env.JAVA_HOME) {
  const jbr = firstExisting([
    win && "C:\\Program Files\\Android\\Android Studio\\jbr",
    win && process.env.LOCALAPPDATA && path.join(process.env.LOCALAPPDATA, "Programs", "Android Studio", "jbr"),
    "/Applications/Android Studio.app/Contents/jbr/Contents/Home",
    "/opt/android-studio/jbr",
    path.join(home, "android-studio", "jbr"),
  ]);
  if (jbr) env.JAVA_HOME = jbr;
}

if (!fs.existsSync(path.join(client, "node_modules", "@capacitor", "cli"))) fail("Run `npm run setup` first.");

run("npm", ["run", "build:app"], client, env);
run("npx", ["cap", "sync", "android"], client, env);
run(win ? "gradlew.bat" : "./gradlew", ["assembleDebug"], android, env);

const apk = path.join(android, "app", "build", "outputs", "apk", "debug", "app-debug.apk");
if (!fs.existsSync(apk)) fail("Gradle finished but no APK was produced.");
const out = path.join(root, "StyleSync-Android.apk");
fs.copyFileSync(apk, out);
console.log(`\n✔ Android app ready: ${out} (${(fs.statSync(out).size / 1e6).toFixed(1)} MB)`);
console.log("  Copy it to your phone and open it, or download it from My Model & profile → Get the Android app.\n");
