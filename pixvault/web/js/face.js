/** The engraved face: a generic 3D face cut into lines, the way banknote portraits are. No library, plain WebGL 2.
    `state` is plain numbers, so GSAP can tween it. */

const SHEET = { x: [-12.5, 12.5], y: [-15.5, 14.5], z: [-5, 8] };
const EDGE = 64; // the ruled lines run far past the face, off the sides of the screen
const SLICE = 0.27; // tilting the cuts makes the lines curve around the form

const COMMON = `#version 300 es
precision highp float;
uniform mat4 uView; uniform vec2 uShift, uLamp; uniform float uAspect, uSweep, uTime, uLampOn, uLampSize;
vec4 place(vec3 p) { vec4 c = uView * vec4(p, 1.); c.xy += uShift * c.w; return c; }
float lampAt(vec4 c) { vec2 d = c.xy / c.w - uLamp; d.x *= uAspect; return uLampOn * (1. - smoothstep(uLampSize * .82, uLampSize, length(d))); }
float passed(float y) { return smoothstep(-1.2, 1.2, y - mix(16., -17., uSweep)); }
float front(float y) { float d = (y - mix(16., -17., uSweep)) / 1.5; return exp(-d * d); }
`;

const LINES_V = `${COMMON}
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNormal; layout(location=2) in vec3 aInfo; // side, tone, face
uniform vec3 uLight; uniform float uStep, uPx, uLines, uFine;
out float vEdge, vHalf, vLamp, vFront, vFace, vDim;
void main() {
  vec3 n = normalize(aNormal), l = normalize(uLight);
  float face = aInfo.z, near = front(aPos.y) * face, after = passed(aPos.y) * face;
  float diffuse = max(dot(n, l), 0.), spec = pow(max(dot(reflect(-l, n), vec3(0., 0., 1.)), 0.), 18.);
  float shade = aInfo.y * (.1 + .95 * diffuse * diffuse) + .4 * spec * aInfo.y;
  shade = mix(.07, clamp(shade, .05, .95), face * smoothstep(.16, .5, n.z));
  vec3 p = aPos;
  p.y += near * .5 * sin(p.x * 5. + uTime * 7.) + after * uFine * sin(p.x * 9. + p.y * 21.);
  p.z += near * .9;
  float grow = clamp(uLines * 1.6 - .6 * abs(aPos.y) / 26., 0., 1.);
  float h = uStep * .5 * mix(shade, max(shade, .55), near) * grow;
  vec3 up = normalize(vec3(0., max(n.z, .15), -n.y));
  vec4 c = place(p);
  float px = uPx * c.w;
  vHalf = h / px; vEdge = aInfo.x * (vHalf + 1.);
  gl_Position = place(p + up * aInfo.x * (h + px));
  vLamp = lampAt(c); vFront = near; vFace = face; vDim = grow;
}`;
const LINES_F = `#version 300 es
precision highp float;
in float vEdge, vHalf, vLamp, vFront, vFace, vDim; uniform vec3 uPale, uGlow, uDeep; uniform float uDark; out vec4 o;
void main() {
  float a = clamp(vHalf - abs(vEdge) + .5, 0., 1.) * min(1., .25 + vHalf * 1.5) * step(.001, vDim);
  float seen = max(vLamp, uDark) * vFace;
  vec3 c = mix(mix(uPale, uDeep, seen * .82), uGlow, clamp(vFront * 1.3, 0., 1.));
  a *= mix(.42, 1., vFace);
  o = vec4(c * a, a);
}`;
const SOLID_V = `${COMMON}
layout(location=0) in vec3 aPos;
void main() { gl_Position = place(aPos - vec3(0., 0., .38)); }`;
const SOLID_F = `#version 300 es
precision mediump float; out vec4 o; void main() { o = vec4(0.); }`;
const MESH_V = `${COMMON}
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aStray;
uniform float uMesh, uSize, uSpread; out float vShow, vMoved;
void main() {
  float moved = passed(aPos.y);
  vec3 p = aPos + vec3(0., 0., .25) + aStray * moved * uSpread * (1. + .12 * sin(uTime * 1.7 + aStray.x * 9.));
  p.z += front(aPos.y) * 1.2;
  vec4 c = place(p);
  gl_Position = c; gl_PointSize = uSize * (1. + front(aPos.y));
  vShow = max(uMesh, lampAt(c)); vMoved = moved;
}`;
const MESH_F = `#version 300 es
precision highp float; in float vShow, vMoved; uniform vec3 uHot, uGlow; uniform float uAlpha, uRound; out vec4 o;
void main() {
  float a = vShow * uAlpha;
  if (uRound > 0.) a *= 1. - smoothstep(.32, .5, length(gl_PointCoord - .5));
  o = vec4(mix(uHot, uGlow, vMoved) * a, a);
}`;

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

function program(gl, vertex, fragment) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  const at = {};
  for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
    const { name } = gl.getActiveUniform(p, i);
    at[name] = gl.getUniformLocation(p, name);
  }
  return { p, at };
}

function vao(gl, data, sizes, index) {
  const v = gl.createVertexArray();
  gl.bindVertexArray(v);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const stride = sizes.reduce((a, b) => a + b, 0) * 4;
  let offset = 0;
  sizes.forEach((size, i) => {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, size, gl.FLOAT, false, stride, offset);
    offset += size * 4;
  });
  if (index) {
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);
  }
  gl.bindVertexArray(null);
  return v;
}

function unpack(buffer) {
  const [w, h, points, edges] = new Uint16Array(buffer, 0, 4);
  const size = w * h;
  let at = 8;
  const take = (Type, count) => {
    const part = new Type(buffer.slice(at, at + count * Type.BYTES_PER_ELEMENT));
    at += count * Type.BYTES_PER_ELEMENT;
    return part;
  };
  return { w, h, heights: take(Uint16Array, size), tones: take(Uint8Array, size), points: take(Int16Array, points * 3), edges: take(Uint16Array, edges * 2) };
}

function sampler({ w, h, heights, tones }) {
  const read = (grid, x, y) => {
    const u = ((x - SHEET.x[0]) / (SHEET.x[1] - SHEET.x[0])) * (w - 1), v = ((SHEET.y[1] - y) / (SHEET.y[1] - SHEET.y[0])) * (h - 1);
    if (u < 0 || v < 0 || u >= w - 1 || v >= h - 1) return null;
    const i = u | 0, j = v | 0, fx = u - i, fy = v - j, k = j * w + i;
    return (grid[k] * (1 - fx) + grid[k + 1] * fx) * (1 - fy) + (grid[k + w] * (1 - fx) + grid[k + w + 1] * fx) * fy;
  };
  const span = SHEET.z[1] - SHEET.z[0];
  return { height: (x, y) => ((read(heights, x, y) ?? 0) / 65535) * span + SHEET.z[0], tone: (x, y) => (read(tones, x, y) ?? 199) / 255 };
}

function buildLines({ height, tone }, step) {
  const data = [], index = [];
  const xs = [], wings = [];
  for (let x = -EDGE; x < -12.5; x += 5) xs.push(x);
  for (let x = -EDGE; x <= EDGE; x += 8) wings.push(x);
  for (let i = 0; i <= 230; i++) xs.push(-12.4 + (24.8 * i) / 230);
  for (let x = EDGE - 50; x <= EDGE; x += 5) xs.push(x);
  for (let v = -30; v <= 34; v += step) {
    const flat = v > 21 || v < -15.4;
    const first = data.length / 9;
    let count = 0;
    for (const x of flat ? wings : xs) {
      let y = v;
      for (let k = 0; k < 7; k++) y = v - SLICE * (height(x, y) - SHEET.z[0]);
      const z = height(x, y), e = 0.14;
      const nx = (height(x - e, y) - height(x + e, y)) / (2 * e), ny = (height(x, y - e) - height(x, y + e)) / (2 * e);
      const face = flat ? 0 : Math.min(1, Math.max(0, (z - SHEET.z[0] - 0.4) / 3.4));
      for (const side of [-1, 1]) data.push(x, y, z, nx, ny, 1, side, tone(x, y), face);
      if (count++) {
        const b = first + (count - 1) * 2;
        index.push(b - 2, b - 1, b, b, b - 1, b + 1);
      }
    }
  }
  return { data: new Float32Array(data), index: new Uint32Array(index) };
}

function buildSolid({ height }) {
  const nx = 110, ny = 132, data = [], index = [];
  for (let j = 0; j <= ny; j++)
    for (let i = 0; i <= nx; i++) {
      const x = -12.4 + (24.8 * i) / nx, y = -15.4 + (29.8 * j) / ny;
      data.push(x, y, height(x, y));
      if (i < nx && j < ny) {
        const k = j * (nx + 1) + i;
        index.push(k, k + 1, k + nx + 1, k + 1, k + nx + 2, k + nx + 1);
      }
    }
  return { data: new Float32Array(data), index: new Uint32Array(index) };
}

function buildMesh({ points }) {
  const data = new Float32Array(points.length * 2);
  let seed = 7;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let i = 0; i < points.length / 3; i++) {
    for (let k = 0; k < 3; k++) data[i * 6 + k] = points[i * 3 + k] / 1000;
    for (let k = 0; k < 3; k++) data[i * 6 + 3 + k] = random() * (k === 2 ? 0.8 : 1);
  }
  return data;
}

/** Turn, tilt and perspective in one column-major matrix. */
function view(yaw, pitch, scale, aspect) {
  const f = 3.6, away = 62, cy = Math.cos(yaw), sy = Math.sin(yaw), cx = Math.cos(pitch), sx = Math.sin(pitch), s = scale;
  const r = [cy, sx * sy, -cx * sy, 0, cx, sx, sy, -sx * cy, cx * cy];
  const near = 1, far = 160, a = -(far + near) / (far - near), b = (-2 * far * near) / (far - near);
  const out = new Float32Array(16);
  for (let c = 0; c < 3; c++) {
    const x = r[c * 3] * s, y = r[c * 3 + 1] * s, z = r[c * 3 + 2] * s;
    out.set([(x * f) / aspect, y * f, z * a, -z], c * 4);
  }
  out.set([0, 0.4 * s * f, -away * a + b, away], 12);
  return out;
}

export async function createFace(canvas) {
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) return null;
  const raw = unpack(await (await fetch(new URL("../face.bin", import.meta.url))).arrayBuffer());
  const sheet = sampler(raw);
  const step = Math.min(innerWidth, innerHeight * 1.4) < 700 ? 0.3 : 0.2;
  const lines = buildLines(sheet, step), solid = buildSolid(sheet), dots = buildMesh(raw);
  const programs = { lines: program(gl, LINES_V, LINES_F), solid: program(gl, SOLID_V, SOLID_F), mesh: program(gl, MESH_V, MESH_F) };
  const shapes = {
    lines: vao(gl, lines.data, [3, 3, 3], lines.index), solid: vao(gl, solid.data, [3], solid.index), mesh: vao(gl, dots, [3, 3], raw.edges),
  };
  const css = getComputedStyle(document.documentElement);
  const colour = Object.fromEntries(["pale", "glow", "deep", "hot"].map((n) => [n, rgb(css.getPropertyValue(`--gl-${n}`).trim())]));

  const state = { x: 0, y: 0, scale: 1, yaw: 0, pitch: 0, lines: 1, dark: 0, mesh: 0, sweep: 0, spread: 2.2, lamp: 0, lampX: 0, lampY: 0, lampSize: 0.34, lightX: -0.5, lightY: 0.55, leanX: 0, leanY: 0 };
  let ratio = Math.min(devicePixelRatio || 1, 2), running = false, seen = false, last = 0, slow = 0, frame = 0;

  function resize() {
    const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (w && h && (canvas.width !== w || canvas.height !== h)) Object.assign(canvas, { width: w, height: h });
  }

  function draw(time = 0) {
    resize();
    const s = state, aspect = canvas.width / canvas.height;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const matrix = view(s.yaw + s.leanX, s.pitch + s.leanY, s.scale, aspect);
    const use = ({ p, at }) => {
      gl.useProgram(p);
      gl.uniformMatrix4fv(at.uView, false, matrix);
      gl.uniform2f(at.uShift, s.x, s.y);
      gl.uniform1f(at.uSweep, s.sweep);
      if (at.uAspect) gl.uniform1f(at.uAspect, aspect);
      if (at.uTime) gl.uniform1f(at.uTime, time / 1000);
      if (at.uLamp) gl.uniform2f(at.uLamp, s.lampX, s.lampY);
      if (at.uLampOn) gl.uniform1f(at.uLampOn, s.lamp);
      if (at.uLampSize) gl.uniform1f(at.uLampSize, s.lampSize);
      return at;
    };
    gl.enable(gl.DEPTH_TEST);
    gl.colorMask(false, false, false, false);
    use(programs.solid);
    gl.bindVertexArray(shapes.solid);
    gl.drawElements(gl.TRIANGLES, solid.index.length, gl.UNSIGNED_INT, 0);

    gl.colorMask(true, true, true, true);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    let at = use(programs.lines);
    gl.uniform3f(at.uLight, s.lightX, s.lightY, 0.72);
    gl.uniform1f(at.uStep, step);
    gl.uniform1f(at.uPx, 2 / (canvas.height * 3.6 * s.scale));
    gl.uniform1f(at.uLines, s.lines);
    gl.uniform1f(at.uFine, 0.035);
    gl.uniform1f(at.uDark, s.dark);
    gl.uniform3fv(at.uPale, colour.pale);
    gl.uniform3fv(at.uGlow, colour.glow);
    gl.uniform3fv(at.uDeep, colour.deep);
    gl.bindVertexArray(shapes.lines);
    gl.drawElements(gl.TRIANGLES, lines.index.length, gl.UNSIGNED_INT, 0);

    if (s.mesh > 0.005 || s.lamp > 0.005) {
      gl.disable(gl.DEPTH_TEST);
      at = use(programs.mesh);
      gl.uniform1f(at.uMesh, s.mesh);
      gl.uniform1f(at.uSpread, s.spread);
      gl.uniform1f(at.uSize, Math.max(3, canvas.height / 210) * Math.sqrt(s.scale));
      gl.uniform3fv(at.uHot, colour.hot);
      gl.uniform3fv(at.uGlow, colour.glow);
      gl.bindVertexArray(shapes.mesh);
      gl.uniform1f(at.uAlpha, 0.62);
      gl.uniform1f(at.uRound, 0);
      gl.drawElements(gl.LINES, raw.edges.length, gl.UNSIGNED_SHORT, 0);
      gl.uniform1f(at.uAlpha, 1);
      gl.uniform1f(at.uRound, 1);
      gl.drawArrays(gl.POINTS, 0, dots.length / 6);
    }
    gl.bindVertexArray(null);
  }

  function loop(time) {
    frame = 0;
    if (!running || !seen || document.hidden) return;
    // Older graphics chips: give up sharpness before giving up smoothness.
    if (last && time - last > 34 && time - last < 400) slow++;
    else slow = Math.max(0, slow - 0.5);
    last = time;
    if (slow > 12 && ratio > 0.7) {
      ratio *= 0.75;
      slow = 0;
    }
    draw(time);
    frame = requestAnimationFrame(loop);
  }
  const wake = () => {
    last = 0;
    if (!frame) frame = requestAnimationFrame(loop);
  };
  new IntersectionObserver(([entry]) => {
    seen = entry.isIntersecting;
    if (seen) wake();
  }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  new ResizeObserver(() => !running && draw()).observe(canvas);
  canvas.addEventListener("webglcontextlost", () => ((running = false), canvas.classList.add("lost")));

  return {
    state, draw,
    start: () => ((running = true), wake()),
    stop: () => (running = false),
  };
}
