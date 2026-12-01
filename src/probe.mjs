// Quick check: does Chrome on this machine run both renderers on the real GPU?
import { chromium } from "playwright";
import fs from "node:fs";

const E = process.env;
const list = (v) => (v || "").split(/[ ,]+/).filter(Boolean);
const flags = ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPUDeveloperFeatures", "--ignore-gpu-blocklist",
  "--enable-gpu-rasterization", "--disable-gpu-vsync", "--disable-frame-rate-limit", ...list(E.CHROME_FLAGS)];
const exe = E.CHROME_PATH || ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/opt/google/chrome/chrome",
  "/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium"].find(p => fs.existsSync(p));
const vols = JSON.parse(fs.readFileSync("web/data/volumes.json", "utf8"));
const v = vols.reduce((a, b) => (a.bytes <= b.bytes ? a : b));
const browser = await chromium.launch({ executablePath: exe, headless: E.HEADLESS === "1", args: flags });
console.log(`Browser: ${exe || "Playwright Chromium"} ${browser.version()}`);
let bad = 0;
for (const api of ["webgl", "webgpu"]) {
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  await page.goto(`${E.BASE_URL || "http://127.0.0.1:8765"}/index.html?api=${api}&vol=${v.id}&step=1&mode=bone&w=640&h=360&dur=1&warmup=0.2`);
  const r = await page.waitForFunction(() => window.__result, null, { timeout: 60000 }).then(h => h.jsonValue())
    .catch(e => ({ ok: false, error: e.message }));
  const soft = /swiftshader|llvmpipe|software|basic render/i.test(r.gpu || "");
  if (!r.ok || soft) bad++;
  console.log(`  ${api.padEnd(6)} ${r.ok ? "OK " : "FAIL"} ${r.ok ? `${r.gpu}  (${r.fpsWall.toFixed(0)} FPS at 640x360)` : r.error}` +
    (soft ? "   <-- SOFTWARE renderer, results would not reflect your GPU" : ""));
  await page.close();
}
await browser.close();
process.exit(bad ? 2 : 0);
