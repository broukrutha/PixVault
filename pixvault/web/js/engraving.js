/** Turns the photo on the page into engraved lines while it is being worked on. Drawn on this device, for show only. */
import { calm, gsap } from "./motion.js";

const VERTEX = `#version 300 es
in vec2 aAt; out vec2 vAt; void main() { vAt = vec2(aAt.x, 1. - aAt.y); gl_Position = vec4(aAt * 2. - 1., 0., 1.); }`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 vAt; out vec4 o;
uniform sampler2D uPhoto; uniform vec2 uSize; uniform float uTime, uAmount, uBand, uSweep, uDone, uGap; uniform vec4 uFaces[6]; uniform int uCount;
uniform vec3 uPale, uGlow, uStage;
float light(vec2 p) { return dot(texture(uPhoto, p).rgb, vec3(.299, .587, .114)); }
void main() {
  float inside = 0., level = 0.;
  for (int i = 0; i < uCount; i++) {
    vec4 f = uFaces[i]; vec2 mid = (f.xy + f.zw) * .5, half_ = (f.zw - f.xy) * .62;
    float d = length((vAt - mid) / half_), k = 1. - smoothstep(.86, 1.06, d);
    if (k > inside) { inside = k; level = (vAt.y - f.y) / (f.w - f.y); }
  }
  float at = uBand > .5 ? vAt.y : level;
  float front = exp(-pow((at - uSweep) / .045, 2.)) * (uBand > .5 ? 1. : inside);
  vec2 px = vAt * uSize;
  float row = px.y + (light(vAt) - .5) * uGap * 1.5 + front * sin(px.x * .9 / uGap + uTime * 9.) * uGap * .6;
  float cell = abs(fract(row / uGap) - .5) * 2.;
  float width = mix(.06, .92, pow(light(vec2(vAt.x, (floor(row / uGap) + .5) * uGap / uSize.y)), 1.25));
  float soft = 2. / uGap;
  float line = 1. - smoothstep(width - soft, width + soft, cell);
  float done = inside * step(level, uDone);
  vec3 ink = mix(uPale * mix(.42, 1., inside), uGlow, clamp(max(front, done * .85), 0., 1.));
  vec3 photo = texture(uPhoto, vAt).rgb;
  float amount = uBand > .5 ? smoothstep(.05, .6, exp(-pow((at - uSweep) / .11, 2.))) * uAmount : uAmount;
  o = vec4(mix(photo, mix(uStage, ink, line), amount), 1.);
}`;

export function createEngraving(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(gl.getAttribLocation(program, "aAt"), 2, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
    gl.texParameteri(gl.TEXTURE_2D, key, value);
  const at = (name) => gl.getUniformLocation(program, name);
  const css = getComputedStyle(document.documentElement);
  for (const [name, token] of [["uPale", "--gl-pale"], ["uGlow", "--gl-glow"], ["uStage", "--stage"]]) {
    const hex = css.getPropertyValue(token).trim();
    gl.uniform3fv(at(name), [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));
  }
  const state = { amount: 0, band: 0, sweep: -0.2, done: 0 };
  let faces = [], sweeping = null, on = false;

  function draw(time) {
    if (!on || !canvas.clientWidth) return;
    const ratio = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    gl.viewport(0, 0, w, h);
    gl.uniform2f(at("uSize"), w, h);
    gl.uniform1f(at("uGap"), Math.max(5, canvas.clientHeight / 110) * ratio);
    gl.uniform1f(at("uTime"), time);
    for (const key of ["amount", "band", "sweep", "done"]) gl.uniform1f(at(`u${key[0].toUpperCase()}${key.slice(1)}`), state[key]);
    gl.uniform1i(at("uCount"), faces.length);
    if (faces.length) gl.uniform4fv(at("uFaces"), faces.flat());
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  const run = (band, duration) => {
    on = true;
    canvas.hidden = false;
    state.band = band;
    gsap.killTweensOf(state);
    sweeping?.kill();
    sweeping = gsap.fromTo(state, { sweep: -0.2 }, { sweep: 1.2, duration, ease: "sine.inOut", repeat: -1, repeatDelay: 0.15 });
    gsap.ticker.add(draw);
    gsap.to(state, { amount: 1, duration: 0.7, ease: "power2.inOut" });
  };
  return {
    async photo(img) {
      await img.decode().catch(() => {});
      if (!img.naturalWidth) return;
      const scale = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
      const small = document.createElement("canvas");
      small.width = Math.max(1, Math.round(img.naturalWidth * scale));
      small.height = Math.max(1, Math.round(img.naturalHeight * scale));
      small.getContext("2d").drawImage(img, 0, 0, small.width, small.height);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, small);
    },
    /** One band of lines passing over the photo. */
    search: () => !calm() && ((state.amount = 0), run(1, 1.1)),
    /** The whole photo engraved, with the chosen faces lighting up as work gets done. */
    work(boxes) {
      faces = boxes;
      state.done = -0.3;
      if (!calm()) run(0, 1.9);
    },
    progress: (value) => gsap.to(state, { done: value * 1.35 - 0.2, duration: 0.6, overwrite: "auto" }),
    stop() {
      if (!on) return;
      gsap.to(state, { amount: 0, duration: 0.35, onComplete: () => {
        on = false;
        sweeping?.kill();
        gsap.ticker.remove(draw);
        canvas.hidden = true;
      } });
    },
  };
}
