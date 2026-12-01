// Drives Chrome through every benchmark condition and saves the results.
// Environment variables (all optional):
//   BASE_URL   http://127.0.0.1:8765      DURATION 30     WARMUP 3     REPS 5
//   APIS "webgl webgpu"   STEPS "0.5 1.0"   MODES "bone teeth mip"   SCALES "1 0.75 0.5"
//   WIDTH 1920  HEIGHT 1080   HEADLESS 0   CHROME_PATH (auto)   CHROME_FLAGS (extra)
//   DEVICE_LABEL (name for this machine in the results)   OUT results
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const E = process.env;
const list = (v, d) => (v || d).split(/[ ,]+/).filter(Boolean);
const cfg = {
  base: E.BASE_URL || "http://127.0.0.1:8765",
  dur: +(E.DURATION || 30), warmup: +(E.WARMUP || 3), reps: +(E.REPS || 5),
  apis: list(E.APIS, "webgl webgpu"), steps: list(E.STEPS, "0.5 1.0"),
  modes: list(E.MODES, "bone teeth mip"), scales: list(E.SCALES, "1 0.75 0.5").map(Number),
  w: +(E.WIDTH || 1920), h: +(E.HEIGHT || 1080),
  headless: E.HEADLESS === "1", out: E.OUT || "results",
  device: E.DEVICE_LABEL || os.hostname(),
};

// Linux Chrome needs these to expose WebGPU (Vulkan) and to ignore GPU blocklists.
const flags = [
  "--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPUDeveloperFeatures",
  "--ignore-gpu-blocklist", "--enable-gpu-rasterization",
  "--disable-gpu-vsync", "--disable-frame-rate-limit",
  "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
  "--disable-backgrounding-occluded-windows",
  ...list(E.CHROME_FLAGS, ""),
];

function findChrome() {
  if (E.CHROME_PATH) return E.CHROME_PATH;
  for (const p of ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/opt/google/chrome/chrome",
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium"]) if (fs.existsSync(p)) return p;
  return undefined; // fall back to Playwright's bundled Chromium
}

const stats = (a) => {
  const s = [...a].sort((x, y) => x - y), q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  const mean = s.reduce((x, y) => x + y, 0) / s.length;
  const sd = Math.sqrt(s.reduce((x, y) => x + (y - mean) ** 2, 0) / Math.max(1, s.length - 1));
  return { median: q(0.5), p95: q(0.95), p99: q(0.99), mean, sd };
};

const main = async () => {
  const volumes = JSON.parse(fs.readFileSync("web/data/volumes.json", "utf8"))
    .filter(v => cfg.scales.some(s => Math.abs(s - v.scale) < 1e-6));
  if (!volumes.length) throw new Error("No prepared volumes match SCALES; run preprocessing first.");
  const raw = path.join(cfg.out, "raw"), shots = path.join(cfg.out, "shots");
  fs.mkdirSync(raw, { recursive: true }); fs.mkdirSync(shots, { recursive: true });
  const csvPath = path.join(cfg.out, `summary_${cfg.device}.csv`);
  const header = "device,gpu,api,volume,texture,scale,dims,step,mode,rep,frames,fps_wall,ft_median_ms,ft_p95_ms,ft_p99_ms,ft_mean_ms,ft_sd_ms,fps_median,ttfr_ms,first_frame_ms,fetch_ms,tex_mb,js_heap_mb,error\n";
  if (!fs.existsSync(csvPath)) fs.writeFileSync(csvPath, header);

  const exe = findChrome();
  console.log(`Chrome: ${exe || "Playwright bundled Chromium"}  headless=${cfg.headless}`);
  const browser = await chromium.launch({ executablePath: exe, headless: cfg.headless, args: flags });
  const env = { device: cfg.device, os: `${os.type()} ${os.release()}`, cpu: os.cpus()[0]?.model,
    ramGB: Math.round(os.totalmem() / 1e9), browser: browser.version(), flags, cfg, started: new Date().toISOString() };
  fs.writeFileSync(path.join(cfg.out, `environment_${cfg.device}.json`), JSON.stringify(env, null, 1));

  const conds = [];
  for (const v of volumes) for (const step of cfg.steps) for (const mode of cfg.modes) for (const api of cfg.apis)
    conds.push({ v, step, mode, api });
  // Interleave APIs and shuffle order per repetition to spread thermal/drift effects.
  let seed = 42; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
  const total = conds.length * cfg.reps; let n = 0;
  const t0 = Date.now();

  for (let rep = 1; rep <= cfg.reps; rep++) {
    const order = [...conds].sort(() => rnd() - 0.5);
    for (const c of order) {
      n++;
      const tag = `${cfg.device}_${c.api}_${c.v.id}_st${c.step}_${c.mode}`;
      const url = `${cfg.base}/index.html?api=${c.api}&vol=${c.v.id}&step=${c.step}&mode=${c.mode}` +
        `&w=${cfg.w}&h=${cfg.h}&dur=${cfg.dur}&warmup=${cfg.warmup}`;
      const ctx = await browser.newContext({ viewport: { width: cfg.w, height: cfg.h }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      page.on("console", m => { if (m.type() === "error") console.log("   [page]", m.text()); });
      let res;
      try {
        await page.goto(url);
        await page.waitForFunction(() => window.__result, null, { timeout: (cfg.dur + cfg.warmup + 120) * 1000, polling: 500 });
        res = await page.evaluate(() => window.__result);
        if (res.ok && rep === 1) { // fixed views for image-quality comparison (SSIM)
          for (const deg of [0, 90]) {
            const url64 = await page.evaluate(d => window.captureView(d), deg);
            fs.writeFileSync(path.join(shots, `${tag}_a${deg}.png`), Buffer.from(url64.split(",")[1], "base64"));
          }
        }
      } catch (e) { res = { ok: false, error: String(e.message).split("\n")[0] }; }
      await ctx.close();

      const eta = ((Date.now() - t0) / n) * (total - n) / 60000;
      const row = [cfg.device, `"${(res.gpu || "").replace(/"/g, "'")}"`, c.api, c.v.volume, c.v.id, c.v.scale,
        c.v.dims.join("x"), c.step, c.mode, rep];
      if (res.ok) {
        const s = stats(res.frameTimes);
        fs.writeFileSync(path.join(raw, `${tag}_r${rep}.json`), JSON.stringify(res));
        row.push(res.frames, res.fpsWall.toFixed(2), s.median.toFixed(3), s.p95.toFixed(3), s.p99.toFixed(3),
          s.mean.toFixed(3), s.sd.toFixed(3), (1000 / s.median).toFixed(2), res.ttfrMs.toFixed(1),
          res.firstFrameMs.toFixed(1), res.fetchMs.toFixed(1), (res.texBytes / 1e6).toFixed(2),
          res.jsHeapMB == null ? "" : res.jsHeapMB.toFixed(1), "");
        console.log(`[${n}/${total}] ${c.api.padEnd(6)} ${c.v.id} step ${c.step} ${c.mode.padEnd(5)} rep ${rep}: ` +
          `${(1000 / s.median).toFixed(1)} FPS (p95 ${s.p95.toFixed(1)} ms)  ETA ${eta.toFixed(0)} min`);
      } else {
        row.push(...Array(13).fill(""), `"${(res.error || "").replace(/"/g, "'")}"`);
        console.log(`[${n}/${total}] ${c.api} ${c.v.id} ${c.mode} rep ${rep}: FAILED - ${res.error}`);
      }
      fs.appendFileSync(csvPath, row.join(",") + "\n");
    }
  }
  await browser.close();
  console.log(`Done. Results in ${csvPath}`);
};

main().catch(e => { console.error(e); process.exit(1); });
