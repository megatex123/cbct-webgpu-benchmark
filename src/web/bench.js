// CBCT direct volume rendering benchmark: WebGL2 vs WebGPU.
// Both back ends run the same fragment-shader ray caster (same transfer
// functions, step size, early ray termination, gradient shading), so the
// graphics API is the only difference.
//
// URL parameters:
//   api=webgl|webgpu  vol=<texture id, e.g. phantom_s1>  step=<voxels, e.g. 0.5>
//   mode=bone|teeth|mip  w=<px> h=<px>  dur=<seconds>  warmup=<seconds>
//   interactive=1  (free orbit with the mouse, no timing)
//
// Timing: every frame is synchronised with the GPU before the next one
// (WebGL: 1-pixel readPixels, WebGPU: queue.onSubmittedWorkDone), so frame
// times measure real GPU work and are not capped by the display's vsync.

const P = new URLSearchParams(location.search);
const cfg = {
  api: P.get("api") || "webgl",
  vol: P.get("vol") || "phantom_s1",
  step: parseFloat(P.get("step") || "0.5"),
  mode: P.get("mode") || "bone",
  w: parseInt(P.get("w") || "1920"),
  h: parseInt(P.get("h") || "1080"),
  dur: parseFloat(P.get("dur") || "30"),
  warmup: parseFloat(P.get("warmup") || "3"),
  interactive: P.get("interactive") === "1",
};
const MODES = { mip: 0, bone: 1, teeth: 2 };
// [lo, hi, opacity] on the 0..1 value scale (HU -1000..3000 mapped to 0..1)
const TF = { mip: [0, 1, 1], bone: [0.38, 0.55, 0.06], teeth: [0.6, 0.75, 0.10] };
const MAX_STEPS = 4096;

const hud = document.getElementById("hud");
const canvas = document.getElementById("c");
canvas.width = cfg.w; canvas.height = cfg.h;
canvas.style.width = cfg.w + "px"; canvas.style.height = cfg.h + "px";
const T0 = performance.now();

// ---------- small matrix helpers (column-major, like GL/WGSL) ----------
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(e, c, up) {
  let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
  let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
}
function mul(a, b) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
function invert(m) {
  const inv = new Array(16);
  inv[0] = m[5]*m[10]*m[15]-m[5]*m[11]*m[14]-m[9]*m[6]*m[15]+m[9]*m[7]*m[14]+m[13]*m[6]*m[11]-m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15]+m[4]*m[11]*m[14]+m[8]*m[6]*m[15]-m[8]*m[7]*m[14]-m[12]*m[6]*m[11]+m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15]-m[4]*m[11]*m[13]-m[8]*m[5]*m[15]+m[8]*m[7]*m[13]+m[12]*m[5]*m[11]-m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14]+m[4]*m[10]*m[13]+m[8]*m[5]*m[14]-m[8]*m[6]*m[13]-m[12]*m[5]*m[10]+m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15]+m[1]*m[11]*m[14]+m[9]*m[2]*m[15]-m[9]*m[3]*m[14]-m[13]*m[2]*m[11]+m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15]-m[0]*m[11]*m[14]-m[8]*m[2]*m[15]+m[8]*m[3]*m[14]+m[12]*m[2]*m[11]-m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15]+m[0]*m[11]*m[13]+m[8]*m[1]*m[15]-m[8]*m[3]*m[13]-m[12]*m[1]*m[11]+m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14]-m[0]*m[10]*m[13]-m[8]*m[1]*m[14]+m[8]*m[2]*m[13]+m[12]*m[1]*m[10]-m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15]-m[1]*m[7]*m[14]-m[5]*m[2]*m[15]+m[5]*m[3]*m[14]+m[13]*m[2]*m[7]-m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15]+m[0]*m[7]*m[14]+m[4]*m[2]*m[15]-m[4]*m[3]*m[14]-m[12]*m[2]*m[7]+m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15]-m[0]*m[7]*m[13]-m[4]*m[1]*m[15]+m[4]*m[3]*m[13]+m[12]*m[1]*m[7]-m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14]+m[0]*m[6]*m[13]+m[4]*m[1]*m[14]-m[4]*m[2]*m[13]-m[12]*m[1]*m[6]+m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11]+m[1]*m[7]*m[10]+m[5]*m[2]*m[11]-m[5]*m[3]*m[10]-m[9]*m[2]*m[7]+m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11]-m[0]*m[7]*m[10]-m[4]*m[2]*m[11]+m[4]*m[3]*m[10]+m[8]*m[2]*m[7]-m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11]+m[0]*m[7]*m[9]+m[4]*m[1]*m[11]-m[4]*m[3]*m[9]-m[8]*m[1]*m[7]+m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10]-m[0]*m[6]*m[9]-m[4]*m[1]*m[10]+m[4]*m[2]*m[9]+m[8]*m[1]*m[6]-m[8]*m[2]*m[5];
  let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  det = 1 / det;
  return inv.map(v => v * det);
}

// Camera orbits the volume around its z axis (axial direction), 15 deg elevation.
function camera(angleDeg, elevDeg = 15) {
  const a = angleDeg * Math.PI / 180, el = elevDeg * Math.PI / 180, d = 1.9;
  const eye = [d * Math.cos(el) * Math.cos(a), d * Math.cos(el) * Math.sin(a), d * Math.sin(el)];
  const vp = mul(perspective(40 * Math.PI / 180, cfg.w / cfg.h, 0.1, 10), lookAt(eye, [0, 0, 0], [0, 0, 1]));
  return { invVP: invert(vp), eye };
}

// ---------- uniforms shared by both back ends ----------
// invVP mat4 | camPos vec4 | box vec4 (xyz scale, w stepLen) | tf vec4 (lo, hi, opacity, mode)
// | res vec4 (w, h, maxSteps, refStep) | tex vec4 (1/X, 1/Y, 1/Z, 0)   = 144 bytes
function uniforms(meta, angleDeg) {
  const { invVP, eye } = camera(angleDeg);
  const phys = meta.dims.map((d, i) => d * meta.spacing[i]);
  const m = Math.max(...phys);
  const box = phys.map(p => p / m);
  // Use the same axis for the step's voxel normalization as for the box's
  // physical normalization, so "cfg.step voxels" means the same real-world
  // distance regardless of anisotropic spacing.
  const maxDim = meta.dims[phys.indexOf(m)];
  const stepLen = cfg.step / maxDim;
  const maxSteps = Math.min(MAX_STEPS, Math.ceil(Math.sqrt(3) / stepLen) + 1);
  const [lo, hi, op] = TF[cfg.mode];
  const u = new Float32Array(36);
  u.set(invVP, 0);
  u.set([eye[0], eye[1], eye[2], 1], 16);
  u.set([box[0], box[1], box[2], stepLen], 20);
  u.set([lo, hi, op, MODES[cfg.mode]], 24);
  u.set([cfg.w, cfg.h, maxSteps, 1 / 512], 28);
  u.set([1 / meta.dims[0], 1 / meta.dims[1], 1 / meta.dims[2], 0], 32);
  return u;
}

// ---------- shaders (identical logic) ----------
const GLSL_VS = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const GLSL_FS = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D vol;
layout(std140) uniform U { mat4 invVP; vec4 camPos; vec4 box; vec4 tf; vec4 res; vec4 tex; };
out vec4 outColor;
vec3 grad(vec3 p) {
  vec3 d = tex.xyz;
  return vec3(texture(vol, p + vec3(d.x,0,0)).r - texture(vol, p - vec3(d.x,0,0)).r,
              texture(vol, p + vec3(0,d.y,0)).r - texture(vol, p - vec3(0,d.y,0)).r,
              texture(vol, p + vec3(0,0,d.z)).r - texture(vol, p - vec3(0,0,d.z)).r);
}
void main() {
  vec2 ndc = vec2(gl_FragCoord.x / res.x * 2.0 - 1.0, gl_FragCoord.y / res.y * 2.0 - 1.0);
  vec4 wp = invVP * vec4(ndc, 1.0, 1.0); wp /= wp.w;
  vec3 ro = camPos.xyz, rd = normalize(wp.xyz - ro);
  vec3 bmin = -0.5 * box.xyz, bmax = 0.5 * box.xyz;
  vec3 t0 = (bmin - ro) / rd, t1 = (bmax - ro) / rd;
  vec3 tmin = min(t0, t1), tmax = max(t0, t1);
  float tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), tf_ = min(min(tmax.x, tmax.y), tmax.z);
  if (tn >= tf_) { outColor = vec4(0, 0, 0, 1); return; }
  float stepLen = box.w; int maxSteps = int(res.z); int mode = int(tf.w);
  float alphaExp = stepLen / res.w;
  vec3 L = normalize(-rd + vec3(0.0, 0.0, 0.3));
  vec4 acc = vec4(0.0); float mx = 0.0; float t = tn;
  for (int i = 0; i < ${MAX_STEPS}; i++) {
    if (i >= maxSteps || t > tf_) break;
    vec3 p = (ro + rd * t) / box.xyz + 0.5;
    float v = texture(vol, p).r;
    if (mode == 0) { mx = max(mx, v); }
    else {
      float a = smoothstep(tf.x, tf.y, v) * tf.z;
      if (a > 0.002) {
        a = 1.0 - pow(1.0 - a, alphaExp);
        vec3 n = grad(p); float gl = length(n);
        float diff = gl > 1e-4 ? abs(dot(n / gl, L)) : 1.0;
        vec3 base = mode == 1 ? vec3(0.93, 0.88, 0.78) : vec3(0.98, 0.97, 0.95);
        vec3 c = base * (0.25 + 0.75 * diff);
        acc.rgb += (1.0 - acc.a) * a * c; acc.a += (1.0 - acc.a) * a;
        if (acc.a > 0.95) break;
      }
    }
    t += stepLen;
  }
  outColor = mode == 0 ? vec4(vec3(mx), 1.0) : vec4(acc.rgb, 1.0);
}`;

const WGSL = /* wgsl */`
struct U { invVP: mat4x4f, camPos: vec4f, box: vec4f, tf: vec4f, res: vec4f, tex: vec4f };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var samp: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn s(p: vec3f) -> f32 { return textureSampleLevel(vol, samp, p, 0.0).r; }
fn grad(p: vec3f) -> vec3f {
  let d = u.tex.xyz;
  return vec3f(s(p + vec3f(d.x,0,0)) - s(p - vec3f(d.x,0,0)),
               s(p + vec3f(0,d.y,0)) - s(p - vec3f(0,d.y,0)),
               s(p + vec3f(0,0,d.z)) - s(p - vec3f(0,0,d.z)));
}
@fragment fn fs(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  // WebGPU framebuffer y points down; flip so rays match WebGL exactly
  let ndc = vec2f(fc.x / u.res.x * 2.0 - 1.0, 1.0 - fc.y / u.res.y * 2.0);
  var wp = u.invVP * vec4f(ndc, 1.0, 1.0); wp = wp / wp.w;
  let ro = u.camPos.xyz; let rd = normalize(wp.xyz - ro);
  let bmin = -0.5 * u.box.xyz; let bmax = 0.5 * u.box.xyz;
  let t0 = (bmin - ro) / rd; let t1 = (bmax - ro) / rd;
  let tmin = min(t0, t1); let tmax = max(t0, t1);
  let tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0)); let tfar = min(min(tmax.x, tmax.y), tmax.z);
  if (tn >= tfar) { return vec4f(0, 0, 0, 1); }
  let stepLen = u.box.w; let maxSteps = i32(u.res.z); let mode = i32(u.tf.w);
  let alphaExp = stepLen / u.res.w;
  let L = normalize(-rd + vec3f(0.0, 0.0, 0.3));
  var acc = vec4f(0.0); var mx = 0.0; var t = tn;
  for (var i = 0; i < ${MAX_STEPS}; i++) {
    if (i >= maxSteps || t > tfar) { break; }
    let p = (ro + rd * t) / u.box.xyz + 0.5;
    let v = s(p);
    if (mode == 0) { mx = max(mx, v); }
    else {
      var a = smoothstep(u.tf.x, u.tf.y, v) * u.tf.z;
      if (a > 0.002) {
        a = 1.0 - pow(1.0 - a, alphaExp);
        let n = grad(p); let gl = length(n);
        var diff = 1.0; if (gl > 1e-4) { diff = abs(dot(n / gl, L)); }
        var base = vec3f(0.98, 0.97, 0.95); if (mode == 1) { base = vec3f(0.93, 0.88, 0.78); }
        let c = base * (0.25 + 0.75 * diff);
        acc = vec4f(acc.rgb + (1.0 - acc.a) * a * c, acc.a + (1.0 - acc.a) * a);
        if (acc.a > 0.95) { break; }
      }
    }
    t += stepLen;
  }
  if (mode == 0) { return vec4f(vec3f(mx), 1.0); }
  return vec4f(acc.rgb, 1.0);
}`;

// ---------- back ends ----------
async function initWebGL(meta, data) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
  if (!gl) throw new Error("WebGL2 not available");
  const sh = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, GLSL_VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, GLSL_FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, meta.dims[0], meta.dims[1], meta.dims[2], 0, gl.RED, gl.UNSIGNED_BYTE, data);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.uniform1i(gl.getUniformLocation(prog, "vol"), 0);
  const ubo = gl.createBuffer();
  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
  gl.bufferData(gl.UNIFORM_BUFFER, 144, gl.DYNAMIC_DRAW);
  gl.uniformBlockBinding(prog, gl.getUniformBlockIndex(prog, "U"), 0);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
  gl.viewport(0, 0, cfg.w, cfg.h);
  const px = new Uint8Array(4);
  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  const gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  return {
    gpu,
    async frame(angle) {
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, uniforms(meta, angle));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); // wait for the GPU
    },
    async capture(angle) { // full-frame RGBA, top row first
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, uniforms(meta, angle));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const buf = new Uint8Array(cfg.w * cfg.h * 4);
      gl.readPixels(0, 0, cfg.w, cfg.h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
      const out = new Uint8ClampedArray(buf.length), row = cfg.w * 4;
      for (let y = 0; y < cfg.h; y++) out.set(buf.subarray((cfg.h - 1 - y) * row, (cfg.h - y) * row), y * row);
      return out;
    },
  };
}

async function initWebGPU(meta, data) {
  if (!navigator.gpu) throw new Error("WebGPU not available (navigator.gpu missing)");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU adapter not available");
  const device = await adapter.requestDevice();
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const mod = device.createShaderModule({ code: WGSL });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter(m => m.type === "error");
  if (errs.length) throw new Error(errs.map(m => m.message).join("\n"));
  const pipe = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: mod, entryPoint: "vs" },
    fragment: { module: mod, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  const tex = device.createTexture({
    dimension: "3d", size: meta.dims, format: "r8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: tex }, data,
    { bytesPerRow: meta.dims[0], rowsPerImage: meta.dims[1] }, meta.dims);
  const samp = device.createSampler({ magFilter: "linear", minFilter: "linear",
    addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
  const ubo = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: ubo } },
    { binding: 1, resource: tex.createView() },
    { binding: 2, resource: samp },
  ] });
  const ai = adapter.info || {};
  const gpu = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(" ") || "unknown";
  return {
    gpu,
    async frame(angle) {
      device.queue.writeBuffer(ubo, 0, uniforms(meta, angle));
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{
        view: ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store",
        clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone(); // wait for the GPU
    },
    async capture(angle) { // full-frame RGBA, top row first
      device.queue.writeBuffer(ubo, 0, uniforms(meta, angle));
      const tex = ctx.getCurrentTexture();
      const bpr = Math.ceil(cfg.w * 4 / 256) * 256;
      const rb = device.createBuffer({ size: bpr * cfg.h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{
        view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: rb, bytesPerRow: bpr }, [cfg.w, cfg.h]);
      device.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(rb.getMappedRange());
      const out = new Uint8ClampedArray(cfg.w * cfg.h * 4), bgra = format === "bgra8unorm";
      for (let y = 0; y < cfg.h; y++) for (let x = 0; x < cfg.w; x++) {
        const i = y * bpr + x * 4, o = (y * cfg.w + x) * 4;
        out[o] = src[i + (bgra ? 2 : 0)]; out[o + 1] = src[i + 1]; out[o + 2] = src[i + (bgra ? 0 : 2)]; out[o + 3] = 255;
      }
      rb.unmap(); rb.destroy();
      return out;
    },
  };
}

// ---------- benchmark ----------
// Yield to the browser between frames with a MessageChannel task. Do NOT use
// setTimeout(0): browsers clamp nested timeouts to >= 4 ms, which hit the WebGL
// loop (synchronous frame) but not the WebGPU loop (awaits the GPU), giving the
// two APIs different GPU idle time per frame and biasing the comparison.
const yieldChannel = new MessageChannel();
let yieldResolve = null;
yieldChannel.port1.onmessage = () => { const r = yieldResolve; yieldResolve = null; if (r) r(); };
const yieldTask = () => new Promise(r => { yieldResolve = r; yieldChannel.port2.postMessage(0); });

async function run() {
  const tf0 = performance.now();
  const meta = await (await fetch(`data/${cfg.vol}.json`)).json();
  const data = new Uint8Array(await (await fetch(`data/${cfg.vol}.raw`)).arrayBuffer());
  const fetchMs = performance.now() - tf0;
  const tu0 = performance.now();
  const r = cfg.api === "webgpu" ? await initWebGPU(meta, data) : await initWebGL(meta, data);
  await r.frame(0); // first frame (includes texture upload and shader compile)
  const ttfrMs = performance.now() - T0;
  const firstFrameMs = performance.now() - tu0;
  // Fixed-view capture for the image-quality (SSIM) comparison: returns a PNG data URL.
  window.captureView = async (deg) => {
    const px = await r.capture(deg);
    const c2 = document.createElement("canvas"); c2.width = cfg.w; c2.height = cfg.h;
    c2.getContext("2d").putImageData(new ImageData(px, cfg.w, cfg.h), 0, 0);
    return c2.toDataURL("image/png");
  };

  if (cfg.interactive) {
    let ang = 0, drag = false, lx = 0;
    canvas.onmousedown = e => { drag = true; lx = e.clientX; };
    onmouseup = () => { drag = false; };
    onmousemove = e => { if (drag) { ang -= (e.clientX - lx) * 0.4; lx = e.clientX; } };
    const loop = async () => {
      const t = performance.now(); await r.frame(ang);
      hud.textContent = `${cfg.api} ${r.gpu} | ${cfg.vol} ${cfg.mode} step ${cfg.step} | ${(performance.now() - t).toFixed(1)} ms`;
      requestAnimationFrame(loop);
    };
    loop();
    return;
  }

  // warm-up: orbit without recording
  let ws = performance.now();
  while (performance.now() - ws < cfg.warmup * 1000) {
    await r.frame(((performance.now() - ws) / (cfg.warmup * 1000)) * 360);
    await yieldTask();
  }
  // measured run: one full orbit spread over `dur` seconds
  const times = [];
  const start = performance.now();
  let now = start;
  while (now - start < cfg.dur * 1000) {
    const angle = ((now - start) / (cfg.dur * 1000)) * 360;
    const t = performance.now();
    await r.frame(angle);
    times.push(performance.now() - t);
    await yieldTask(); // let the browser present the frame
    now = performance.now();
    if (times.length % 30 === 0) hud.textContent = `${cfg.api} ${cfg.vol} ${cfg.mode} ${times.length} frames`;
  }
  const wall = (performance.now() - start) / 1000;
  hud.textContent = "";
  window.__result = {
    ok: true, ...cfg, gpu: r.gpu, dims: meta.dims, texBytes: meta.bytes,
    frames: times.length, wallSec: wall, fpsWall: times.length / wall,
    fetchMs, firstFrameMs, ttfrMs,
    jsHeapMB: performance.memory ? performance.memory.usedJSHeapSize / 1e6 : null,
    frameTimes: times.map(t => Math.round(t * 1000) / 1000),
  };
}

run().catch(e => { console.error(e); hud.textContent = "ERROR: " + e.message; window.__result = { ok: false, error: String(e.message || e), ...cfg }; });
