// One object made of bars. It is a record, a page of words, 527 sounds, a wall with one odd brick, and a question.
// All movement between those shapes happens on the graphics card, so scrolling stays smooth on phones.
const THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.min.js";

const NOISE = `
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 p){ return vnoise(p) * .55 + vnoise(p * 2.1 + 7.) * .3 + vnoise(p * 4.3 + 3.) * .15; }`;

const BAR_VERTEX = `
attribute vec4 a0, a1, a2, a3, a4;      // where a bar stands in each shape, and how tall it is
attribute vec3 aWidth;                  // its width as a bar, as a word, and elsewhere
attribute vec4 aRnd;                    // three random numbers, and 1 for the odd one
uniform float uState, uT, uLevel, uHover, uFog, uFat;
varying vec3 vN; varying vec2 vUv2; varying vec4 vRnd; varying float vFog, vLit;
vec4 at(float i){ return i < .5 ? a0 : i < 1.5 ? a1 : i < 2.5 ? a2 : i < 3.5 ? a3 : a4; }
float wide(float i){ return i < .5 ? aWidth.x : i < 1.5 ? aWidth.y : i < 2.5 ? aWidth.x * uFat : aWidth.z; }
vec3 upOf(float i, vec3 p){ return i > 1.5 && i < 2.5 ? normalize(p + vec3(0., 1e-4, 0.)) : vec3(0, 1, 0); }
void main(){
  float i = min(floor(uState), 3.), f = uState - i, d = aRnd.x * .42;
  float k = smoothstep(d, d + .58, f), m = sin(k * 3.14159), odd = aRnd.w;
  vec4 A = at(i), B = at(i + 1.);
  float w0 = (i < .5 ? 1. - k : 0.), w1 = (i < .5 ? k : i < 1.5 ? 1. - k : 0.), w2 = (i > .5 && i < 1.5 ? k : i > 1.5 && i < 2.5 ? 1. - k : 0.);
  float w3 = (i > 1.5 && i < 2.5 ? k : i > 2.5 ? 1. - k : 0.);
  vec3 p = mix(A.xyz, B.xyz, k); float h = mix(A.w, B.w, k), w = mix(wide(i), wide(i + 1.), k);
  vec3 up = normalize(mix(upOf(i, A.xyz), upOf(i + 1., B.xyz), k) + vec3(0., 1e-4, 0.));
  float r = length(a0.xz), ang = atan(a0.z, a0.x);
  float wave = .35 + .65 * abs(sin(r * 1.15 - uT * 1.5 + sin(ang * 3.) * .8)) * (.55 + .45 * sin(ang * 5. + uT * .6)) + uLevel * 1.4 * aRnd.y;
  h *= mix(1., mix(wave, 1., odd), w0);
  p.z += w1 * (mod(a1.z + uT * 1.1 + 44., 50.) - 44. - a1.z);                       // the page of words keeps rolling
  h *= 1. + w2 * .7 * sin(uT * 3. + aRnd.y * 40.) * aRnd.z;
  p += w3 * odd * vec3(sin(uT * .9) * .35, cos(uT * 1.2) * .3, 0.);
  p += m * 1.7 * vec3(sin(aRnd.y * 37. + uT), cos(aRnd.z * 29. + uT * .8), sin(aRnd.x * 41.));
  vec3 v = position * vec3(w, h, mix(w, .22, w1)), n = normal;
  v *= 1. + odd * uHover * .25;
  float turn = m * (aRnd.y * 8. - 4.) + w3 * odd * uT * .9;                         // bars tumble while they travel
  float c = cos(turn), s = sin(turn); mat2 R = mat2(c, -s, s, c);
  v.y -= h * .5 * (m + w3 * odd); v.yz = R * v.yz; n.yz = R * n.yz; v.xz = mix(v.xz, R * v.xz, w3 * odd); v.y += h * .5 * (m + w3 * odd);
  vec3 t = normalize(cross(up, vec3(.01, 0., 1.))), b = cross(t, up);
  vec3 wp = p + t * v.x + up * v.y + b * v.z;
  vN = normalize(mat3(modelMatrix) * (t * n.x + up * n.y + b * n.z)); vUv2 = uv; vRnd = aRnd;
  vLit = w1 * step(.93, fract(aRnd.y * 7.3 + floor(uT * 1.6 + aRnd.x * 2.) * .137));
  vec4 mv = viewMatrix * modelMatrix * vec4(wp, 1.); vFog = smoothstep(uFog, uFog + 21., -mv.z); gl_Position = projectionMatrix * mv;
}`;

const BAR_FRAGMENT = `
uniform float uDot, uVenom, uThin; uniform vec3 uInk;
varying vec3 vN; varying vec2 vUv2; varying vec4 vRnd; varying float vFog, vLit;
void main(){
  vec3 paper = vec3(.945, .925, .875), acid = vec3(.843, 1., .118), blue = vec3(.294, .357, 1.), orange = vec3(1., .54, .12), hot = vec3(1., .24, .43);
  float r = vRnd.z; vec3 base = r < .74 ? paper : r < .87 ? acid : r < .95 ? blue : orange;
  base = mix(base, acid, vLit); base = mix(base, vec3(dot(base, vec3(.33))), uVenom); base = mix(base, hot, vRnd.w);
  float l = dot(normalize(vN), normalize(vec3(.45, .8, .55)));
  vec2 g = mat2(.707, -.707, .707, .707) * gl_FragCoord.xy / uDot; float dots = length(fract(g) - .5);
  float shade = smoothstep(.62, -.35, l) * mix(.78, .4, vRnd.w);                                      // printed shadow: dots that grow
  vec3 c = mix(base, uInk, step(dots, shade * .72));
  vec2 e = min(vUv2, 1. - vUv2) / max(fwidth(vUv2), 1e-4);
  float small = uThin * smoothstep(.17, .36, max(fwidth(vUv2).x, fwidth(vUv2).y));            // far bars on a phone: colour instead of outline
  c = mix(mix(uInk, base * (.72 + .28 * step(.3, l)), small), c, smoothstep(.6, 1.5, min(e.x, e.y)) * (1. - small * .75));                              // inked edges
  gl_FragColor = vec4(mix(c, uInk, vFog * .92), 1.);
}`;

const FINAL_FRAGMENT = `
uniform sampler2D tScene, tText, tLogo, tGlyph; uniform vec2 uRes, uLogo; uniform float uT, uAscii, uOpen, uScroll, uDpr, uVenom, uFade, uSide, uEdge; uniform vec2 uBand; uniform vec3 uInk;
varying vec2 vUv; ${NOISE}
vec3 hue(float i){ i = mod(i, 4.); return i < 1. ? vec3(.843, 1., .118) : i < 2. ? vec3(1., .24, .43) : i < 3. ? vec3(.294, .357, 1.) : vec3(1., .54, .12); }
void main(){
  float asp = uRes.x / uRes.y; vec2 q = vec2(vUv.x * asp, vUv.y);
  float c = fbm(q * 1.5 + vec2(uT * .025, -uScroll * .5)), band = floor(c * 7.) / 7.;
  vec3 bg = uInk + band * vec3(.075, .045, .13) + smoothstep(.05, .0, abs(fract(c * 7.) - .04)) * vec3(.10, .07, .2);
  // The text needs calm: bars and bright words dissolve on the left (or at the bottom of a phone).
  float room = uSide > .5 ? smoothstep(.455, .56, vUv.x + (fbm(q * 5. + 3.) - .5) * .26) : smoothstep(uEdge + .005, uEdge + .05, vUv.y + (fbm(q * 9. + 3.) - .5) * .07);
  if (uSide < .5) room *= 1. - smoothstep(uBand.x - .04, uBand.x, vUv.y) * (1. - smoothstep(uBand.y, uBand.y + .04, vUv.y));
  float rows = asp > 1. ? 6. : 9., y = vUv.y * rows, row = floor(y), dir = mod(row, 2.) * 2. - 1.;
  vec2 tu = vec2(fract(vUv.x * asp * rows / 8. * .5 + dir * (uT * .012 + uScroll * .16) + row * .37), (mod(row, 8.) + fract(y)) / 8.);
  float word = texture2D(tText, tu).r, lit = smoothstep(.52, .6, fbm(q * 2.1 + vec2(uT * .07, row * 3.)));
  bg = mix(bg, mix(uInk + vec3(.085, .07, .15), hue(row + floor(uT * .1)) * .8, lit * .75 * room), word * uFade * mix(.55, 1., room));
  if (uSide < .5) bg = mix(uInk, bg, mix(.0, 1., room));                               // on a phone nothing at all moves behind the text
  float n = fbm(q * 3.2 + uT * .04), am = smoothstep(n - .06, n + .06, uAscii * 1.25 - .12);
  vec4 s = texture2D(tScene, vUv); vec3 col = mix(bg, s.rgb, s.a * step(.5, room + (hash(floor(vUv * uRes / (3. * uDpr))) - .5) * .9));
  if (am > .001) {
    vec2 cell = vec2(9., 14.) * uDpr, id = floor(vUv * uRes / cell), cu = (id + .5) * cell / uRes;
    vec4 a = texture2D(tScene, cu); float L = dot(a.rgb, vec3(.3, .55, .15)) * a.a, g = floor(clamp(L * 1.15, 0., .999) * 16.);
    float ink = texture2D(tGlyph, vec2((g + fract(vUv.x * uRes.x / cell.x)) / 16., fract(vUv.y * uRes.y / cell.y))).r;
    col = mix(col, mix(uInk, a.rgb * 1.2 + .06, ink * step(.02, L)), am * room);
  }
  col = mix(col, vec3(smoothstep(.25, .6, dot(col, vec3(.4, .5, .1)))) * vec3(.95, .97, 1.), uVenom * .92);
  if (uOpen < 1.) {                                                                  // the opening logo melts away
    float wob = (1. - smoothstep(0., .32, uOpen)) * .16 + smoothstep(.55, 1., uOpen) * .22;
    vec2 lu = (vUv - .5) * uRes / uLogo + .5 + (vec2(fbm(q * 5. + uT * .8), fbm(q * 5. - uT * .7 + 9.)) - .5) * wob;
    float inside = step(0., lu.x) * step(lu.x, 1.) * step(0., lu.y) * step(lu.y, 1.);
    vec3 L = texture2D(tLogo, lu).rgb * inside; float born = smoothstep(.0, .3, uOpen + (fbm(q * 7.) - .5) * .35);
    vec3 cover = mix(uInk, hue(floor(c * 9.)), L.g * (1. - L.r) * born); cover = mix(cover, vec3(.843, 1., .118), L.r * born);
    float hole = fbm(q * 2.6 + 4.) * .8 + .1, go = smoothstep(.55, 1., uOpen) * 1.1;
    col = mix(cover, col, step(hole, go)); col = mix(col, vec3(1., .24, .43), step(hole - .035, go) * step(go, hole) * step(.56, uOpen));
  }
  col += (hash(vUv * uRes + fract(uT) * 91.) - .5) * .045;
  gl_FragColor = vec4(col, 1.);
}`;

function texture(T, w, h, draw) {
  const c = document.createElement("canvas"); c.width = w; c.height = h; draw(c.getContext("2d"), w, h);
  const t = new T.CanvasTexture(c); t.colorSpace = T.NoColorSpace; t.minFilter = T.LinearFilter; t.generateMipmaps = false; return t;
}

const WORDS = [["LISTEN", "ECHO", "WHO?"], ["सुनो", "आवाज़", "कौन?"], ["聴け", "音", "誰？"], ["ESCUCHA", "RUIDO"], ["СЛУШАЙ", "ЗВУК"], ["اسمع", "صوت"], ["DINLE", "SES", "ODD"], ["ਸੁਣੋ", "들어봐", "ÉCOUTE"]];

export async function createScene(canvas, { mobile = false, reduced = false } = {}) {
  const T = await import(THREE_URL);
  const gl = new T.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance", stencil: false });
  gl.outputColorSpace = T.LinearSRGBColorSpace; gl.autoClear = false;
  const N = mobile ? 820 : 1500, rnd = (() => { let s = 7; return () => (s = (s * 16807) % 2147483647) / 2147483647; })();
  const ODD = mobile ? 330 : 520, a = Array.from({ length: 5 }, () => new Float32Array(N * 4)), wide = new Float32Array(N * 3), rand = new Float32Array(N * 4);
  const put = (s, i, x, y, z, h) => a[s].set([x, y, z, h], i * 4);

  { let i = 0; for (let ring = 0; i < N; ring++) {                                   // 0: a record of standing bars
      const r = (mobile ? .75 : 1.5) + ring * (mobile ? .35 : .43), n = Math.floor(6.283 * r / (mobile ? .33 : .4));
      for (let k = 0; k < n && i < N; k++, i++) { const t = k / n * 6.283 + ring * .31; put(0, i, Math.cos(t) * r, 0, Math.sin(t) * r, .35 + rnd() * 1.1); }
  } }
  { let x = 1e9, z = 7; const W = mobile ? 4.6 : 9.5;                                // 1: rows of words
    for (let i = 0; i < N; i++) { const w = .3 + rnd() * 1.25; if (x + w > W) { x = -W + rnd() * .5; z -= mobile ? .5 : .62; } put(1, i, x + w / 2, -1.5, z, .2); wide[i * 3 + 1] = w; x += w + .2; } }
  for (let i = 0; i < N; i++) {                                                      // 2: 527 spikes, one per sound
    const n = 527, k = (i * 0.61803398875) % 1 * 6.283, inside = i < n || i === ODD, y = inside ? 1 - 2 * ((i % n) + .5) / n : 1 - 2 * rnd(), q = Math.sqrt(1 - y * y);
    const r = inside ? 2.1 : 5.5 + rnd() * 4; put(2, i, Math.cos(k) * q * r, y * r, Math.sin(k) * q * r, inside ? .35 + rnd() * 1.05 : .05);
  }
  { const cols = Math.ceil(Math.sqrt(N * (mobile ? .85 : 1.45))), rowsN = Math.ceil(N / cols), g = mobile ? .37 : .42;   // 3: a wall
    for (let i = 0; i < N; i++) put(3, i, (i % cols - cols / 2 + .5) * g, (Math.floor(i / cols) - rowsN / 2) * g, 0, .3); }
  { const c = document.createElement("canvas"); c.width = c.height = 120; const x = c.getContext("2d", { willReadFrequently: true });   // 4: a question
    x.font = "900 118px 'Dela Gothic One',Impact,sans-serif"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText("?", 60, 64);
    const d = x.getImageData(0, 0, 120, 120).data, pts = []; for (let i = 0; i < 14400; i++) if (d[i * 4 + 3] > 120) pts.push(i);
    for (let i = 0; i < N; i++) { const p = pts[Math.floor(rnd() * pts.length)] || 0; put(4, i, (p % 120 - 60) * .055 + rnd() * .05, (60 - Math.floor(p / 120)) * .055, (rnd() - .5) * 1.1, .2 + rnd() * .12); } }
  for (let i = 0; i < N; i++) { wide[i * 3] = mobile ? .17 : .2; wide[i * 3 + 2] = .27; rand.set([rnd(), rnd(), rnd(), 0], i * 4); }
  rand[ODD * 4 + 3] = 1; wide[ODD * 3] = .34; wide[ODD * 3 + 2] = mobile ? 1.3 : 1.7; a[0][ODD * 4 + 3] = 3.2; a[2][ODD * 4 + 3] = 2.3; a[4][ODD * 4 + 3] = .5; a[1][ODD * 4 + 3] = .7;
  { const o = ODD * 4; a[3].set(mobile ? [1.71, -.35, 2.4, 1.3] : [-.4, .2, 3.4, 1.7], o); a[0].set(mobile ? [0, 0, 0, 3.3] : [-.6, 0, 4.2, 3.4], o); const v = new T.Vector3(mobile ? .5 : .35, mobile ? .55 : .35, mobile ? .67 : .87).normalize().multiplyScalar(2.1); a[2].set([v.x, v.y, v.z, 1.9], o); }

  const box = new T.BoxGeometry(1, 1, 1); box.translate(0, .5, 0);
  const geo = new T.InstancedBufferGeometry(); geo.index = box.index; for (const k of ["position", "normal", "uv"]) geo.setAttribute(k, box.attributes[k]);
  a.forEach((x, s) => geo.setAttribute("a" + s, new T.InstancedBufferAttribute(x, 4)));
  geo.setAttribute("aWidth", new T.InstancedBufferAttribute(wide, 3)); geo.setAttribute("aRnd", new T.InstancedBufferAttribute(rand, 4)); geo.instanceCount = N;
  const ink = new T.Color(.047, .039, .075), bars = new T.ShaderMaterial({ vertexShader: BAR_VERTEX, fragmentShader: BAR_FRAGMENT, side: T.DoubleSide,
    uniforms: { uState: { value: 0 }, uT: { value: 0 }, uLevel: { value: 0 }, uHover: { value: 0 }, uFog: { value: 9 }, uFat: { value: mobile ? 1.05 : .55 }, uThin: { value: mobile ? 1 : 0 }, uDot: { value: 5 }, uVenom: { value: 0 }, uInk: { value: ink } } });
  const mesh = new T.Mesh(geo, bars); mesh.frustumCulled = false; const world = new T.Scene(), group = new T.Group(); group.add(mesh); world.add(group);
  const cam = new T.PerspectiveCamera(mobile ? 52 : 42, 1, .1, 80);

  const fonts = "'Dela Gothic One','Modak','Lalezar',Impact,sans-serif", tw = mobile ? 1024 : 2048;
  const text = texture(T, tw, tw / 2, (x, w, h) => { x.fillStyle = "#000"; x.fillRect(0, 0, w, h); x.fillStyle = "#fff"; x.textBaseline = "middle"; const rh = h / 8;
    WORDS.forEach((ws, r) => { x.font = `${rh * .82}px ${fonts}`; const line = ws.join("  ") + "  "; const m = x.measureText(line).width, n = Math.max(1, Math.round(w / m)); x.save(); x.scale(w / (m * n), 1); for (let k = 0; k < n; k++) x.fillText(line, k * m, (r + .54) * rh); x.restore(); }); });
  text.wrapS = T.RepeatWrapping;
  const glyph = texture(T, 512, 48, (x, w, h) => { x.fillStyle = "#000"; x.fillRect(0, 0, w, h); x.fillStyle = "#fff"; x.textAlign = "center"; x.textBaseline = "middle"; x.font = "700 34px monospace";
    [..." .·:-=+*xअ聴#%愛@█"].forEach((g, i) => x.fillText(g, i * 32 + 16, 25, 30)); });
  const logo = texture(T, 1024, 512, (x) => { x.textAlign = "center"; x.textBaseline = "middle"; x.lineJoin = "round";
    const t = (s, y, size) => { x.font = `${size}px 'Rubik Wet Paint','Dela Gothic One',Impact,sans-serif`; x.strokeStyle = "#0f0"; x.lineWidth = 30; x.strokeText(s, 512, y, 960); x.fillStyle = "#f00"; x.fillText(s, 512, y, 960); };
    x.fillStyle = "#000"; x.fillRect(0, 0, 1024, 512); t("ANOMALY", 215, 212); t("vector engine", 372, 92); });

  const rt = new T.WebGLRenderTarget(4, 4, { samples: mobile ? 2 : 4, minFilter: T.LinearFilter, magFilter: T.LinearFilter });
  const U = { tScene: { value: rt.texture }, tText: { value: text }, tLogo: { value: logo }, tGlyph: { value: glyph }, uRes: { value: new T.Vector2() }, uLogo: { value: new T.Vector2() }, uT: { value: 0 }, uAscii: { value: 0 },
    uOpen: { value: reduced ? 1 : 0 }, uScroll: { value: 0 }, uDpr: { value: 1 }, uVenom: { value: 0 }, uFade: { value: 1 }, uSide: { value: mobile ? 0 : 1 }, uEdge: { value: .5 }, uBand: { value: new T.Vector2(-2, -1) }, uInk: { value: ink } };
  const last = new T.Scene(); last.add(new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }", fragmentShader: FINAL_FRAGMENT, uniforms: U, depthTest: false })));
  const flat = new T.OrthographicCamera();

  const api = { state: 0, level: 0, ascii: 0, venom: 0, scroll: 0, fade: 1, open: reduced ? 1 : 0, active: true, px: 0, py: 0, hover: 0, frames: 0, base: 0, endBase: 0, textTop: 0, band: null };
  let W = 0, H = 0, dpr = 1, quality = 1; const b0 = bars.uniforms;
  // One line per shape: camera x, y, z, look-at y, z, and how far the object sits from the middle (x, y).
  const SHOTS = [[0, 7.6, 17.6, 0, 0, 5.9, 1.5], [0, 2.4, 8.2, -.6, -7, 3.4, .4], [0, .6, 11, 0, 0, 3.6, 0], [0, 0, 17, 0, 0, 5.2, 0], [0, 0, 11.5, 0, 0, 3.7, 0]];
  // Phones: every shape is centred between the top bar and the text, and is as large as that space allows.
  // e: how far from above we look, hx and hy: half its width and height, ly: its middle.
  const FIT = [{ e: .5, hx: 5.75, hy: 3.9, ly: .7 }, { at: [0, 3.6, 6.6], look: [-1.5, -2.2] }, { e: .1, hx: 3.5, hy: 3.6, ly: 0 }, { e: 0, hx: 2.5, hy: 2.2, ly: .3 }, { e: 0, hx: 2.5, hy: 3.05, ly: -.1 }];
  function fit(i) {
    const f = FIT[i], top = (i === 0 ? api.base : i === 4 ? api.endBase : 0) || innerHeight * .5; if (f.at) return [...f.at, ...f.look, 0, 0, top];
    const tan = Math.tan(cam.fov * Math.PI / 360), d = Math.max(f.hx / (tan * cam.aspect), f.hy / (tan * Math.max(120, top - 78) / H)); return [0, f.ly + Math.sin(f.e) * d, Math.cos(f.e) * d, f.ly, 0, 0, 0, top];
  }
  function size() {
    const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
    dpr = Math.min(window.devicePixelRatio || 1, mobile ? 1.6 : 1.5) * quality; W = w; H = h; gl.setPixelRatio(dpr); gl.setSize(w, h, false);
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr); rt.setSize(pw, ph); U.uRes.value.set(pw, ph); U.uDpr.value = dpr; bars.uniforms.uDot.value = (mobile ? 3.6 : 4.2) * dpr;
    const lw = Math.min(pw * .92, ph * 1.3); U.uLogo.value.set(lw, lw / 2); cam.aspect = w / h; cam.updateProjectionMatrix();
  }
  const v3 = new T.Vector3();
  function oddAt() {                                                                 // where the odd one is on screen
    const s = Math.round(api.state); if (s === 1 || s > 3 || Math.abs(s - api.state) > .15) return null; const o = ODD * 4;
    v3.set(a[s][o], a[s][o + 1], a[s][o + 2]); if (s === 0) v3.y += a[0][o + 3] * .6; if (s === 2) v3.multiplyScalar(1.45); group.updateMatrixWorld(); v3.applyMatrix4(group.matrixWorld).project(cam);
    return { x: (v3.x + 1) / 2 * W, y: (1 - v3.y) / 2 * H };
  }
  let prev = 0, slow = 0, mx = 0, my = 0, t = 0;
  function frame(now) {
    requestAnimationFrame(frame); if (!api.active || document.hidden) { prev = now; return; }
    if (canvas.clientWidth !== W || Math.abs(canvas.clientHeight - H) > 90) size();
    const dt = Math.min(.05, (now - prev) / 1000 || .016); prev = now; t += reduced ? 0 : dt; api.frames++;
    if (dt > .03) slow++; else slow = Math.max(0, slow - .5); if (slow > 45 && quality > .55) { quality -= .18; slow = 0; size(); }     // a slow device gets fewer pixels
    mx += (api.px - mx) * .06; my += (api.py - my) * .06; const s = Math.max(0, Math.min(3.999, api.state)), i = Math.floor(s), f = s - i, k = f * f * (3 - 2 * f), A = mobile ? fit(i) : SHOTS[i], B = mobile ? fit(i + 1) : SHOTS[i + 1], m = A.map((x, j) => x + (B[j] - x) * k);
    cam.position.set(m[0] + mx * .8, m[1] - my * .6, m[2]); cam.lookAt(0, m[3], m[4]); group.position.set(m[5], m[6], 0);
    if (mobile) { cam.setViewOffset(W, H, 0, H / 2 - (68 + m[7]) / 2, W, H); U.uEdge.value = 1 - (api.textTop || m[7]) / H; U.uBand.value.set(...(api.band ? [1 - api.band[1] / H, 1 - api.band[0] / H] : [-2, -1])); b0.uFog.value = Math.max(9, cam.position.length() + (s > .5 && s < 1.6 ? -2 : 1)); }
    const tilt = [0, 0, 0, -.62, -.25], spin = [1, 0, 1, 0, 0], w = spin[i] + (spin[i + 1] - spin[i]) * k; group.rotation.set(0, i === 0 ? mx * .25 * w : w * (Math.sin(t * .25) * .35 + mx * .5) + (1 - w) * mx * .18 + tilt[i] + (tilt[i + 1] - tilt[i]) * k, 0);
    const b = bars.uniforms; b.uState.value = s; b.uT.value = t; b.uLevel.value += (api.level - b.uLevel.value) * .25; b.uHover.value += (api.hover - b.uHover.value) * .15; b.uVenom.value = U.uVenom.value = api.venom;
    U.uT.value = t; U.uAscii.value = api.ascii; U.uScroll.value = api.scroll; U.uOpen.value = api.open; U.uFade.value = api.fade;
    gl.setRenderTarget(rt); gl.setClearColor(0, 0); gl.clear(); gl.render(world, cam); gl.setRenderTarget(null); gl.render(last, flat);
  }
  size(); addEventListener("resize", size); requestAnimationFrame(frame); api.oddAt = oddAt; return api;
}
