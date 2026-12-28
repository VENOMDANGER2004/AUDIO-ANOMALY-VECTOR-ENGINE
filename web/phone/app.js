import { STORIES } from "../data.js";
import { TUBE } from "../youtube.js";
import { createScene } from "./scene.js";

const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), smooth = (x) => x * x * (3 - 2 * x), wait = (ms) => new Promise((r) => setTimeout(r, ms));
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches, mobile = innerWidth <= 860;
matchMedia("(max-width: 860px)").addEventListener("change", () => location.reload());         // a tablet was turned: the 3D scene is laid out once, for one of the two widths
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* private window */ } } };
/** Build an element. Text always goes in as text, never as markup. */
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in e && k !== "role" ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids); return e;
}

/* ------------------------------------------------ torn edges and tape */
{ let s = 11; const r = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (const x of $$(".torn")) { const top = [], bottom = []; for (let i = 0; i <= 44; i++) { top.push(`${i / 44 * 100}% ${(r() * 20).toFixed(1)}px`); bottom.unshift(`${i / 44 * 100}% calc(100% - ${(r() * 14).toFixed(1)}px)`); } x.style.setProperty("--tear", `polygon(${top},${bottom})`); }
  const words = ["SAID  ×  HEARD  ×  ODD  ×  ", "सुनो  ×  LISTEN  ×  聴け  ×  ESCUCHA  ×  "]; $$(".tape div").forEach((d, i) => d.append(el("span", { textContent: words[i].repeat(14) }))); }

/* ------------------------------------------------ hidden things */
const EGGS = ["bars", "venom", "game", "dog"], found = new Set((store.get("eggs") || "").split(",").filter((x) => EGGS.includes(x)));
const showEggs = () => { $("#eggs").textContent = found.size === 4 ? "You found all 4 hidden things. Respect." : `Hidden things found: ${found.size} of 4`; };
function toast(text) { const t = el("div", { className: "toast", textContent: text }); $("#fx").append(t); setTimeout(() => t.remove(), 3600); }
function egg(name, text) { const first = !found.has(name); found.add(name); store.set("eggs", [...found].join()); showEggs(); toast(first ? `${text} (${found.size} of 4 found)` : text); }
function confetti(glyphs, n = 46) {
  if (reduced) return; const colours = ["#d7ff1e", "#ff3d6e", "#8f97ff", "#ff8a1f", "#f1ecdf"];
  for (let i = 0; i < n; i++) { const b = el("b", { textContent: glyphs[i % glyphs.length] }); b.style.cssText = `left:${Math.random() * 100}vw;top:-40px;color:${colours[i % 5]}`; $("#fx").append(b);
    b.animate([{ transform: "none" }, { transform: `translate(${Math.random() * 160 - 80}px,${innerHeight + 90}px) rotate(${Math.random() * 720 - 360}deg)` }], { duration: 1400 + Math.random() * 1500, easing: "ease-in" }).onfinish = () => b.remove(); }
}
showEggs();
const HINTS = { bars: "One bar in the first picture is pink. It likes to be touched.", venom: "Tap the logo five times quickly, or type a five-letter poison.", game: "Beat the detector game in under 12 seconds.", dog: "In the lighthouse story, call the dog three times." };
$("#hint").onclick = () => { const left = EGGS.find((e) => !found.has(e)); $("#hintText").textContent = left ? HINTS[left] : "Nothing left to find. You could run it on your own video now."; };
console.log("%c▮▮▮%c▮%c▮▮  You opened the console, so you are the odd one out. Hello!", "color:#888", "color:#ff3d6e;font-size:20px", "color:#888");

/* ------------------------------------------------ 3D scene and scrolling */
let scene = null; const arts = $$(".chapters article"), hero = $("#top"), how = $("#how"), end = $("#end"); let asciiEgg = 0, ascii = 0, venomOn = false, hurry = false;
const firstVisit = !reduced && !sessionStorageGet("opened"); function sessionStorageGet(k) { try { return sessionStorage.getItem(k); } catch { return null; } }
const heroTitle = $("h1"), endTitle = $("#end h2"), panels = $$(".chapters article > div"), heroWrap = $(".wrap", hero), nav = $(".nav"); const showHero = () => { for (const x of [heroWrap, nav]) { x.style.transition = "opacity .4s ease-out, transform .5s ease-out"; x.style.opacity = 1; x.style.transform = "none"; x.style.pointerEvents = ""; } };
if (firstVisit) { for (const x of [heroWrap, nav]) { x.style.opacity = 0; x.style.pointerEvents = "none"; } heroWrap.style.transform = "translateY(26px)"; setTimeout(() => { hurry = true; if (!scene) showHero(); }, 4500); }      // never leave the page empty, whatever happens

function follow() {
  requestAnimationFrame(follow); if (!scene) return; const vh = innerHeight, r = (e) => e.getBoundingClientRect(), p = (top, a, b) => clamp((a * vh - top) / ((a - b) * vh));
  const H = r(hero), W = r(how), E = r(end); if (H.bottom < vh * .6 && scene.open < 1) { scene.open = 1; showHero(); } scene.active = H.bottom > 0 || (W.top < vh && W.bottom > 0) || E.top < vh;
  scene.state = p(W.top, 1, .1) + p(r(arts[1]).top, .95, .15) + p(r(arts[2]).top, .95, .15) + p(E.top, .85, .1) * .999;
  const target = asciiEgg ? 1 : Math.max(smooth(clamp((-H.top / H.height - .3) / .5)) * (H.bottom > 0 ? 1 : 0), W.top > 0 && W.top < vh ? smooth(W.top / vh) : 0, E.top > 0 && E.top < vh ? smooth(E.top / vh) : 0);
  if (mobile) {                                                                      // phones: bars keep clear of the text, wherever it has scrolled to
    const h = heroTitle.getBoundingClientRect().top, e = endTitle.getBoundingClientRect().top, up = panels.map(r).find((x) => x.top < vh * .5 - 2 && x.bottom > 0);
    scene.base = h + scrollY - 10; scene.endBase = e - E.top - 12; scene.textTop = E.top < vh ? e - 12 : scene.state > .01 ? vh * .5 : h - 10; scene.band = up ? [up.top, up.bottom] : null;
  }
  ascii += (target - ascii) * .14; scene.ascii = ascii; scene.scroll = scrollY / vh; scene.venom += ((venomOn ? 1 : 0) - scene.venom) * .08; scene.fade = W.top < vh && W.bottom > 0 && scene.state < 1.5 ? .35 : 1;
}
(document.fonts?.ready ?? Promise.resolve()).then(() => Promise.race([Promise.all(["Dela Gothic One", "Modak", "Rubik Wet Paint"].map((f) => document.fonts.load(`40px "${f}"`, "अA?"))).catch(() => 0), wait(1200)]))
  .then(() => createScene($("#gl"), { mobile, reduced })).then((s) => {
    scene = s; window.__scene = s; if (!firstVisit) { s.open = 1; showHero(); return; }
    try { sessionStorage.setItem("opened", 1); } catch { /* private window */ }
    const t0 = performance.now(); let speed = 1; const skip = () => { hurry = true; }; for (const e of ["pointerdown", "keydown", "wheel", "touchmove"]) addEventListener(e, skip, { once: true, passive: true });
    let last = t0; (function step(now) { if (hurry) speed = 6; s.open = Math.min(1, s.open + clamp(now - last, 0, 50) / 2500 * speed); last = now; if (s.open > .72) showHero(); if (s.open < 1) requestAnimationFrame(step); })(t0);
  }).catch((e) => { console.warn("3D is not available here:", e); showHero(); });
follow();
addEventListener("pointermove", (e) => { if (!scene) return; scene.px = e.clientX / innerWidth * 2 - 1; scene.py = e.clientY / innerHeight * 2 - 1; const o = e.pointerType === "mouse" && scene.oddAt(); const near = o && Math.hypot(o.x - e.clientX, o.y - e.clientY) < 46; scene.hover = near ? 1 : 0; document.body.style.cursor = near && !e.target.closest?.("a,button,.torn") ? "pointer" : ""; }, { passive: true });
addEventListener("click", (e) => { if (!scene?.active || e.target.closest("a,button,input,.torn")) return; const o = scene.oddAt(); if (o && Math.hypot(o.x - e.clientX, o.y - e.clientY) < (mobile ? 60 : 48)) { asciiEgg ^= 1; egg("bars", asciiEgg ? "You found the odd one. Everything is text now. Tap it again to go back." : "Back to solid."); } });

const gsap = window.gsap;
if (gsap && window.ScrollTrigger && !reduced) {
  gsap.registerPlugin(ScrollTrigger, ...(window.SplitText ? [SplitText] : []));
  if (window.Lenis && matchMedia("(pointer: fine)").matches) { const lenis = new Lenis({ lerp: .12, anchors: { offset: -60 } }); lenis.on("scroll", ScrollTrigger.update); gsap.ticker.add((t) => lenis.raf(t * 1000)); gsap.ticker.lagSmoothing(0); }
  $$(".tape span").forEach((s, i) => gsap.fromTo(s, { xPercent: i ? -30 : 0 }, { xPercent: i ? 0 : -30, ease: "none", scrollTrigger: { trigger: ".tape", start: "top bottom", end: "bottom top", scrub: .6 } }));
  if (window.SplitText) document.fonts.ready.then(() => $$("h2").forEach((h) => ScrollTrigger.create({ trigger: h, start: "top 94%", once: true, onEnter() { const s = SplitText.create(h, { type: "words,chars" }); gsap.from(s.chars, { yPercent: 46, rotate: 7, scaleY: 1.5, transformOrigin: "50% 100%", duration: .5, stagger: .014, ease: "power3.out", onComplete: () => s.revert() }); } })));
  if (!mobile) gsap.utils.toArray(".chapters article > div").forEach((d) => gsap.fromTo(d, { y: 70 }, { y: -50, ease: "none", scrollTrigger: { trigger: d.parentNode, start: "top bottom", end: "bottom top", scrub: true } }));
  ScrollTrigger.create({ trigger: "#ba", start: "top 85%", once: true, onEnter: () => gsap.from(".bars i", { scaleX: .15, duration: .9, stagger: .04, ease: "power3.out" }) });
  ScrollTrigger.create({ trigger: "#dots", start: "top 90%", once: true, onEnter: () => gsap.from("#dots i", { scale: .2, duration: .35, stagger: { each: .006, from: "random" } }) });
}

/* logo: back to top, and five quick taps */
let taps = []; const typed = []; function venom() { venomOn = !venomOn; document.documentElement.classList.toggle("venom", venomOn); if (venomOn) confetti(["V", "E", "N", "O", "M"], 30); egg("venom", venomOn ? "VENOM mode is on. Do it again to switch it off." : "VENOM mode is off."); }
$("#mark").onclick = () => { const now = Date.now(); taps = [...taps.filter((t) => now - t < 2200), now]; if (taps.length >= 5) { taps = []; venom(); } else scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" }); };
addEventListener("keydown", (e) => { if (e.target.closest?.("input,select,textarea") || e.key.length !== 1) return; typed.push(e.key.toLowerCase()); if (typed.slice(-5).join("") === "venom") { typed.length = 0; venom(); } });

/* ------------------------------------------------ the demo */
const audio = $("#audio"), film = $("#film"), fx = film.getContext("2d"), caption = $("#caption"), alarm = $("#alarm"); let story = null, strict = .01, dogs = 0;
const TAG = { en: "English", hi: "हिन्दी · Hindi", es: "Español · Spanish", ja: "日本語 · Japanese" };
const PLAY = "M7 4v16l13-8z", PAUSE = "M6 4h4v16H6zM14 4h4v16h-4z";
const eng = (text) => text ? el("span", { className: "en tr", lang: "en", textContent: text }) : "";       // English under another language, hidden when the switch is off
{ const box = $("#en"), show = () => document.documentElement.classList.toggle("english", box.checked); box.checked = store.get("english") !== "off"; show(); box.onchange = () => { store.set("english", box.checked ? "on" : "off"); show(); }; }
const planted = (f) => f[0] < story.odd[1] && f[1] > story.odd[0];
function step(n) { $$("#steps li").forEach((li, i) => { li.className = i < n ? "done" : i === n ? "now" : ""; }); }

STORIES.forEach((s, i) => {
  s.lines = []; let line = null, len = 0; const cjk = s.id === "ja";                  // words grouped the way subtitles are
  for (const w of s.words) { const prev = line?.at(-1); if (!prev || /[.?!。।]$/.test(prev[0]) || w[1] - prev[2] > 1 || (cjk ? !w[3] || len > 17 : len > 36)) { line = []; len = 0; s.lines.push(line); } line.push(w); len += w[0].length + 1; }
  s.glyphs = [...new Set(s.words.map((w) => w[0]).join("").replace(/[^\p{L}]/gu, ""))].filter((c) => !/\p{M}/u.test(c));
  $("#stories").append(el("button", { type: "button", role: "tab", id: "story-" + s.id, "aria-controls": "film", onclick: () => pick(i, true) }, el("b", { textContent: s.title, lang: s.id }), s.titleEn ? el("span", { className: "en", textContent: s.titleEn }) : "", s.lang));
});

function pick(i, user) {
  audio.pause(); audio.removeAttribute("src"); story = STORIES[i]; if (user) sound(story); $$("#stories button").forEach((b, k) => { b.setAttribute("aria-selected", k === i); });
  $("#seek").max = story.dur; caption.lang = story.id; caption.textContent = ""; alarm.classList.remove("show"); $("#big").hidden = false; dogs = 0;
  const n = mobile ? 70 : 120; $("#wave").replaceChildren(...Array.from({ length: n }, (_, k) => { const a = Math.floor(k / n * story.env.length), e = Math.max(...story.env.slice(a, a + Math.ceil(story.env.length / n))); const b = el("i"); b.style.height = `${8 + e * 92}%`; return b; }));
  $("#script").textContent = story.words.map((w, k) => (k && !w[3] ? " " : "") + w[0]).join(""); $("#script").lang = story.id; $("#scriptEn").replaceChildren(...story.en ? [el("b", { textContent: "In English" }), el("br"), story.en.map((x) => x[2]).join(" ")] : []);
  $("#chips").replaceChildren(...story.qa.map((q) => el("button", { type: "button", lang: q.l, "aria-pressed": "false", onclick: (e) => answer(q, e.currentTarget) }, q.q, eng(q.qe), el("small", { textContent: TAG[q.l], lang: "en" }))));
  $("#answer").replaceChildren(el("p", { className: "hint", textContent: story.hook })); flags(); tick(true); if (user) step(1);
}
function flags() {
  const list = story.flags[strict], right = list.filter(planted).length, wrong = list.length - right;
  $$("#strict button").forEach((b) => b.setAttribute("aria-checked", +b.dataset.q === strict));
  $("#flags").replaceChildren(...list.map((f) => el("button", { type: "button", className: planted(f) ? "" : "wrong", textContent: `${clock(f[0])}  ${f[2]}`, onclick() { seek(Math.max(0, f[0] - 1.5), true); if (f[2] === "Dog" && ++dogs === 3) { dogs = 0; walkDog(); } } })));
  $("#marks").replaceChildren(...list.map((f) => { const m = el("i"); m.style.cssText = `left:${f[0] / story.dur * 100}%;width:${(f[1] - f[0]) / story.dur * 100}%`; return m; }));
  $("#strictNote").textContent = wrong ? `Looser means more finds, and more wrong guesses. ${wrong === 1 ? "The dashed one is" : `The ${wrong} dashed ones are`} wrong.` : strict === .01 ? "Aims for 1 false alarm in 100 flags. Try Loose to see the trade-off." : `Aims for ${strict * 100} false alarms in 100 flags. It got this one right.`;
}
$$("#strict button").forEach((b) => { b.onclick = () => { strict = +b.dataset.q; flags(); }; });

/** The whole file is fetched once and kept: jumping to a second then works on every host. */
async function sound(s) { s.file ??= fetch(`audio/${s.id}.mp3`).then((x) => { if (!x.ok) throw new Error(); return x.blob(); }).then((b) => URL.createObjectURL(new Blob([b], { type: "audio/mpeg" }))).catch((e) => { s.file = null; throw e; }); const url = await s.file; if (story === s && audio.src !== url) audio.src = url; }
async function ready() { try { await sound(story); return true; } catch { toast("The sound did not load. Check your connection and try again."); return false; } }
async function toggle() { if (!audio.src && !await ready()) return; if (audio.paused) { try { await audio.play(); step(2); } catch { toast("This browser blocked the sound. Tap play once more."); } } else audio.pause(); }
async function seek(t, play) { if (!audio.src && !await ready()) return; const go = () => { audio.currentTime = t; if (play) audio.play().catch(() => 0); tick(true); }; if (audio.readyState > 0) go(); else { audio.addEventListener("loadedmetadata", go, { once: true }); audio.preload = "auto"; audio.load(); } if (play) { step(2); const b = film.getBoundingClientRect(); if (b.top < 60 || b.bottom > innerHeight) film.scrollIntoView({ block: "center", behavior: reduced ? "auto" : "smooth" }); } }
$("#play").onclick = $("#big").onclick = toggle; $("#seek").oninput = (e) => seek(+e.target.value, false);
for (const e of ["play", "pause", "ended"]) audio.addEventListener(e, () => { const on = !audio.paused; $("#play path").setAttribute("d", on ? PAUSE : PLAY); $("#play").setAttribute("aria-label", on ? "Pause" : "Play"); $("#big").hidden = on || audio.currentTime > .1 && !audio.ended; });

/* what is on the little screen: a moving picture drawn with the letters of the story */
const h2 = (a, b) => { const x = Math.sin(a * 127.1 + b * 311.7) * 43758.5; return x - Math.floor(x); };
const ring = (x, y, cx, cy, r) => Math.hypot(x - cx, y - cy) < r;
const FILMS = {
  en(x, y, t, L) { const lx = .85, ly = -.5, dx = x - lx, dy = y - ly, d = Math.hypot(dx, dy), a = Math.atan2(dy, dx), b = Math.PI + Math.sin(t * .6) * .55; let da = Math.abs(a - b); da = Math.min(da, 6.283 - da);
    if (Math.abs(dx) < .13 && Math.abs(dy) < .1) return [1, 1]; if (y > ly + .1 && Math.abs(dx) < .1 + (y - ly) * .1 && y < .5) return Math.floor((y + 1) * 5) % 2 ? [1, 0] : [.75, 3]; if (y > .5) return [.22 + .4 * Math.max(0, Math.sin(x * 7 + t * 1.6 + y * 13)) + L * .3, 2]; if (da < .17 && d < 3) return [.95 - d * .24, 1]; return [h2(x * 31, y * 17) > .985 ? .8 : 0, 0]; },
  hi(x, y, t, L) { if (ring(x, y, -.95, -.5, .28) && !ring(x, y, -.82, -.56, .24)) return [1, 1]; const tx = x + ((t * .22) % 5) - 2.4; if (y > -.05 && y < .42 && tx > -1.5 && tx < 1.7) { const w = ((tx + 9) * 3.2) % 1; return y > .04 && y < .22 && w > .3 && w < .8 ? [1, 3] : [.4, 0]; } if (y > .46 && y < .52) return [.9, 0]; if (y > .52) return [.18 + .16 * h2(Math.floor(x * 9), Math.floor(y * 9)), 2]; return [h2(x * 13, y * 29) > .98 ? .7 : 0, 0]; },
  es(x, y, t, L) { const ex = x / .72, ey = (y - .35) / .42; if (y > .08 && ex * ex + ey * ey < 1) return [.35 + .3 * (ey + .5), 2]; if (y > .02 && y <= .08 && Math.abs(x) < .8) return [1, 0]; if (Math.abs(y - .2) < .06 && Math.abs(x) > .7 && Math.abs(x) < .92) return [.8, 0]; if (ring(x, y, -1.25, .55, .2) || ring(x, y, 1.28, .5, .23)) return [.9, 3]; if (y < 0) { const s = Math.sin(x * 9 + Math.sin(y * 5 + t * 1.8) * 1.2); return Math.abs(x) < .62 && s > .72 - L * .5 ? [.6 * (1 + y), 1] : [0, 0]; } if (y > .78) return [.25, 0]; return [0, 0]; },
  ja(x, y, t, L) { if (x > .55 && x < 1.4 && y < .1 && y > -.8) { if (Math.abs(x - .975) < .025 || Math.abs(y + .35) < .035) return [.8, 0]; return [h2(Math.floor(x * 26), Math.floor(y * 26 + t * 1.5)) > .93 ? 1 : .08, 1]; } if (y > .72) return [.3, 0]; const row = Math.floor((y + 1) / .43), yy = (y + 1) % .43, book = Math.floor((x + 3) * 11), hgt = .2 + h2(book, row) * .18; if (yy > .39) return [.9, 0]; if (x > .5) return [0, 0]; return .39 - yy < hgt ? [.3 + h2(book, row + 9) * .55, 1 + Math.floor(h2(book, row + 3) * 3)] : [0, 0]; },
};
const COL = ["#f1ecdf", "#d7ff1e", "#6f7aff", "#ff8a1f"]; let filmW = 0;
function draw(t, L, odd) {
  const w = film.clientWidth, h = film.clientHeight, d = Math.min(devicePixelRatio || 1, 1.5); if (!w) return; if (w !== filmW) { filmW = w; film.width = w * d; film.height = h * d; }
  const cell = mobile ? 11 : 13, cols = Math.ceil(w / cell), rows = Math.ceil(h / (cell * 1.15)), f = FILMS[story.id], g = story.glyphs; fx.setTransform(d, 0, 0, d, 0, 0); fx.fillStyle = odd ? "#ff3d6e" : "#0c0a13"; fx.fillRect(0, 0, w, h); fx.font = `700 ${cell}px "Mukta","Noto Sans JP",sans-serif`; fx.textBaseline = "top";
  const groups = [[], [], [], []]; for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const x = (c / cols * 2 - 1) * w / h, y = r / rows * 2 - 1; let [v, k] = f(x, y, t, L); if (odd) { const q = Math.hypot(x, y); v = Math.max(v * .7, Math.sin(q * 11 - t * 15) * .9); } if (v > .06) groups[k].push(c, r, v); }
  groups.forEach((G, k) => { fx.fillStyle = odd ? "#0c0a13" : COL[k]; if (!odd) for (let i = 0; i < G.length; i += 3) if (G[i + 2] > .3) { fx.globalAlpha = G[i + 2] * .42; fx.fillRect(G[i] * cell, G[i + 1] * cell * 1.15, cell + .5, cell * 1.15 + .5); }
    for (let i = 0; i < G.length; i += 3) { fx.globalAlpha = Math.min(1, G[i + 2]); fx.fillText(g[Math.floor(h2(G[i], G[i + 1] + Math.floor(t * 1.4 + h2(G[i + 1], G[i]) * 9)) * g.length)], G[i] * cell, G[i + 1] * cell * 1.15); } }); fx.globalAlpha = 1;
}
let shown = null, drawn = 0, seen = true; new IntersectionObserver(([e]) => { seen = e.isIntersecting; }).observe(film); new IntersectionObserver(([e]) => { if (e.isIntersecting && story) sound(story).catch(() => 0); }, { rootMargin: "100% 0px" }).observe(film);
function tick(force) {
  const t = audio.currentTime || 0, L = audio.paused ? 0 : story.env[Math.floor(t * 10)] || 0; if (scene) scene.level = L; if (!force && (!seen || (audio.paused && drawn > 2 && performance.now() - drawn < 180))) return;
  const flag = story.flags[strict].find((f) => t >= f[0] && t <= f[1] && planted(f)), loud = flag && t > story.odd[0] - .2 && t < story.odd[1] + .5 && !audio.paused;
  if (force || performance.now() - drawn > (mobile ? 70 : 45)) { drawn = performance.now(); draw(reduced ? t : performance.now() / 1000, L, loud); }
  alarm.classList.toggle("show", !!loud); if (loud) alarm.textContent = `${flag[2]}?!`;
  $("#time").textContent = clock(t); $("#seek").value = t; const n = $("#wave").children.length, k = Math.floor(t / story.dur * n); $$("#wave i").forEach((b, i) => { b.className = i < k ? "p" : ""; });
  const line = story.lines.findLast((l) => l[0][1] <= t + .02), up = line ? line.filter((w) => w[1] <= t + .02) : [], key = line && t < line.at(-1)[2] + 1.4 ? `${line[0][1]}:${up.length}` : "";   // words appear when they were recognised
  if (key !== shown) { if (!key) caption.replaceChildren(); else { if (shown?.split(":")[0] !== String(line[0][1]) || up.length < caption.children.length) caption.replaceChildren(); for (let i = caption.children.length; i < up.length; i++) caption.append(el("span", { textContent: up[i][0], className: line[i + 1]?.[3] || (up[i][3] && !line[i + 1]) ? "g" : "" })); [...caption.children].forEach((c, i) => c.classList.toggle("on", i === up.length - 1 && !audio.paused)); } shown = key; }
  const en = key && story.en?.findLast((x) => x[0] <= t + .02)?.[2] || ""; if ($("#sub").textContent !== en) $("#sub").textContent = en;
  const win = story.top[clamp(Math.floor(t), 0, story.top.length - 1)], box = $("#heard"), id = win.map((x) => x.join()).join("|"); if (box.dataset.id !== id) { box.dataset.id = id; box.replaceChildren(...win.slice(0, 3).map(([name, p]) => { const d = el("div", {}, el("span", { textContent: name })); d.style.setProperty("--p", p); if (flag && flag[2] === name) d.className = "odd"; return d; })); }
}
(function loop() { requestAnimationFrame(loop); if (story) tick(false); })();

let turn = 0;
async function answer(q, chip) {
  const me = ++turn, box = $("#answer"); $$("#chips button").forEach((b) => b.setAttribute("aria-pressed", b === chip)); box.replaceChildren(el("p", { className: "hint", textContent: "Looking…" })); await wait(reduced ? 0 : 380); if (me !== turn) return;
  const text = q.a || q.s, p = el("p", { className: "a", lang: q.a ? q.l : story.id }); box.replaceChildren(p); const parts = [...text]; if (reduced) p.textContent = text; else for (let i = 0; i < parts.length; i += 2) { p.textContent = parts.slice(0, i + 2).join(""); await wait(16); if (me !== turn) return; }
  if (q.a ? q.ae : q.se) box.append(eng(q.ae || q.se));
  box.append(el("button", { type: "button", className: "src", onclick: () => seek(Math.max(0, q.t - .3), true) }, el("b", { textContent: `▶ ${clock(q.t)}` }), el("span", {}, el("span", { textContent: q.a ? q.s : "Hear it", lang: q.a && !/^Dog/.test(q.s) ? story.id : "en" }), eng(q.a && q.se))));
  if (!q.a) box.append(el("p", { className: "note", textContent: "Without an AI key the app shows the best passage itself, like here. With one, it writes an answer." })); else if (!$("#answer .next")) box.append(el("p", { className: "note next", textContent: "Tap the time to hear the exact moment." })); $$("#steps li").forEach((li) => { li.className = "done"; });
}
function walkDog() { const map = ["0000000110", "1000000111", "0111111110", "0111111100", "0100000100", "0100000100"], size = mobile ? 7 : 10, d = el("div"); d.style.cssText = `position:absolute;bottom:18px;left:0;width:${size * 10}px;height:${size * 6}px`; map.forEach((r, y) => [...r].forEach((c, x) => { if (+c) { const i = el("i"); i.style.cssText = `position:absolute;left:${x * size}px;top:${y * size}px;width:${size}px;height:${size}px;background:#ff3d6e`; d.append(i); } })); $("#fx").append(d);
  d.animate([{ transform: `translateX(-120px)` }, { transform: `translateX(${innerWidth + 120}px)` }], { duration: reduced ? 1 : 5200 }).onfinish = () => d.remove(); if (!reduced) d.animate([{ marginBottom: 0 }, { marginBottom: "14px" }, { marginBottom: 0 }], { duration: 420, iterations: 12 }); egg("dog", "Good dog. He does live on that rock."); }
STORIES.forEach((s) => { s.odd = { en: [32.34, 35.94], hi: [42.74, 44.73], es: [33.58, 37.18], ja: [38.88, 39.75] }[s.id]; });      // where the sound was mixed in
pick(0); step(0);

/* ------------------------------------------------ the little game */
{ const box = $("#game"), pairs = [["O", "Q"], ["अ", "आ"], ["シ", "ツ"], ["n", "ñ"], ["語", "話"]]; let round, t0;
  const next = () => { box.parentNode.classList.add("playing"); if (round === pairs.length) return done(); const [a, b] = pairs[round], n = 28, odd = Math.floor(Math.random() * n), g = el("div", { className: "grid" });
    for (let i = 0; i < n; i++) g.append(el("button", { type: "button", textContent: i === odd ? b : a, onclick(e) { if (i !== odd) { e.currentTarget.className = "no"; return; } round++; next(); } })); box.replaceChildren(el("p", { textContent: `Round ${round + 1} of ${pairs.length}. Tap the one that differs.` }), g); };
  const done = () => { box.parentNode.classList.remove("playing"); const s = (performance.now() - t0) / 1000, win = s < 12; box.replaceChildren(el("p", { textContent: `Done in ${s.toFixed(1)} seconds. On a laptop, the detector checked a whole 47-second story in 0.4.` }), el("button", { type: "button", className: "btn", textContent: "Play again", onclick: start })); if (win) { confetti(pairs.flat()); egg("game", `${s.toFixed(1)} seconds. You have odd eyes.`); } };
  const start = () => { round = 0; t0 = performance.now(); next(); }; $("#gameStart").onclick = start; }

/* ------------------------------------------------ architecture, results, setup */
const FLOW = [
  [["1/-1", "", "You paste a link", "Or drop in a file. The page answers at once, and the slow work happens in the background.", "FastAPI takes the request, Redis keeps the queue, a Celery worker does the work."]],
  [["1/-1", "", "It takes out the sound", "Only the sound is needed, so even a long video becomes small.", "yt-dlp downloads it. FFmpeg turns it into 16 kHz mono audio."]],
  [["1/5", "c1", "Said", "It finds the speech, works out the language, and writes down every word with its time.", "Silero VAD, then a language check, then Parakeet for European languages, Nemotron 3.5 for Hindi, Whisper turbo for the rest. Sentences become E5 vectors plus a word index."],
   ["5/9", "c2", "Heard", "Every second gets a score for each of 527 sounds.", "CED-small audio tagger, trained on AudioSet."],
   ["9/-1", "c3", "Odd", "It marks what happens here and nowhere else in the same recording.", "A self-reference score becomes a p-value. Benjamini-Hochberg control then holds the share of false alarms you asked for."]],
  [["1/-1", "", "Everything goes into one database", "You can search the first minutes while the rest is still being processed.", "PostgreSQL with pgvector. Word search is written in plain SQL."]],
  [["1/-1", "", "You ask, it answers", "It finds the best passages and writes a short answer that shows where it came from.", "Vector and word scores are added, an English reranker reads the top 15, and any OpenAI-compatible model writes the answer. The default is gpt-oss-20b on Groq."]]];
FLOW.forEach((row, i) => { if (i) { const p = el("div", { className: "pipe", "aria-hidden": "true" }); const cols = row.length > 1 || FLOW[i - 1].length > 1 ? ["1/5", "5/9", "9/-1"] : ["1/-1"]; cols.forEach((c) => { const x = el("i"); x.style.gridColumn = c; p.append(x); }); $("#flow").append(p); }
  row.forEach(([col, cls, title, text, tech]) => { const n = el("div", { className: `node ${cls}` }, el("b", { textContent: title }), el("p", { textContent: text }), el("details", {}, el("summary", { textContent: "What’s inside" }), el("p", { textContent: tech }))); n.style.gridColumn = col; $("#flow").append(n); if (row.length > 1 && cls !== "c3") { const s = el("div", { className: "pipe only-phone" }, el("i")); s.style.display = mobile ? "" : "none"; $("#flow").append(s); } }); });

const BA = [["Right passage in the top 5", "higher is better, transcripts with 23% word errors", 65.3, 87.8, "%", 100], ["Words it got wrong, clean speech", "lower is better", 6.2, 1.0, "%", 20], ["Words it got wrong, loud noise", "lower is better", 19.4, 4.6, "%", 20], ["Wait until a 10-minute file is searchable", "lower is better", 94, 8, " s", 100], ["One search over 48,000 passages", "lower is better, fast mode", 119, 15, " ms", 125]];
$("#ba").append(...BA.map(([name, note, a, b, unit, max]) => { const bar = (cls, v, label) => { const i = el("i"); i.style.setProperty("--w", `${v / max * 72}%`); return el("span", { className: cls }, i, el("b", { textContent: v + unit }), label); }; return el("div", {}, el("p", {}, name, el("small", { textContent: note })), el("div", { className: "bars" }, bar("", a, "before"), bar("after", b, "now"))); }));
$("#dots").append(...Array.from({ length: 120 }, (_, i) => el("i", { className: (i * 37) % 120 < 98 ? "" : "miss" })));
const LANGS = { Hindi: [99, 92, 87], Spanish: [97, 96, 94], German: [97, 93, 96], Romanian: [98, 93, 94], Russian: [98, 93, 91], Arabic: [97, 88, 80], Turkish: [94, 85, 89], Vietnamese: [97, 83, 82], Thai: [95, 78, 85], Chinese: [99, 88, 47], Greek: [95, 74, 68] };
const lb = (name) => { $$("#langs button").forEach((b) => b.setAttribute("aria-pressed", b.textContent === name)); const v = LANGS[name], box = $("#lb"); if (!box.children.length) box.append(...v.map(() => el("div", {}, el("span"), el("span"))));
  [`${name} question, ${name} video`, `English question, ${name} video`, `${name} question, English video`].forEach((t, i) => { const d = box.children[i]; d.children[0].textContent = t; d.children[1].textContent = `${v[i]}%`; d.style.setProperty("--p", v[i] / 100); d.className = v[i] < 70 ? "weak" : ""; }); };
$("#langs").append(...Object.keys(LANGS).map((n) => el("button", { type: "button", textContent: n, onclick: () => lb(n) }))); lb("Hindi");

const SETUP = [["Install three free programs", "Docker Desktop, Python 3.11 or newer, and FFmpeg. Start Docker Desktop before you go on.", null], ["Get the project", "Copy this into a terminal. The first time it downloads about 950 MB of models.", "git clone https://github.com/VENOMDANGER2004/AUDIO-ANOMALY-VECTOR-ENGINE.git\ncd AUDIO-ANOMALY-VECTOR-ENGINE\npip install -r requirements.txt\ndocker compose up -d\npython -m engine.models"], ["Start it, in two terminals", "Then open http://localhost:8000. For written answers, copy .env.example to .env and put a free Groq key in it.", "celery -A worker.celery_app worker --pool=solo\npython main.py"]];
$("#todo").append(...SETUP.map(([t, d, code]) => { const li = el("li", {}, el("div", {}, el("b", { textContent: t }), el("p", { textContent: d }))); if (!code) li.append(el("div", { className: "row" }, ...[["Docker Desktop", "https://www.docker.com/products/docker-desktop/"], ["Python", "https://www.python.org/downloads/"], ["FFmpeg", "https://ffmpeg.org/download.html"]].map(([t, href]) => el("a", { className: "btn dark", href, target: "_blank", rel: "noopener", textContent: t })))); if (code) { const b = el("button", { type: "button", textContent: "Copy" }); b.onclick = async () => { try { await navigator.clipboard.writeText(code); b.textContent = "Copied. Paste it in your terminal."; } catch { b.textContent = "Select the text above and copy it"; } setTimeout(() => { b.textContent = "Copy"; }, 2600); }; li.append(el("div", { className: "code" }, el("pre", { textContent: code }), b)); } return li; }));

/* ------------------------------------------------ YouTube videos the app has already listened to */
let tube = null, blocked = false; const youtube = (v, t) => `https://www.youtube.com/watch?v=${v.id}${t ? `&t=${Math.floor(t)}s` : ""}`;
const outside = (v, t) => el("a", { className: "btn", href: youtube(v, t), target: "_blank", rel: "noopener", textContent: t ? `Watch from ${clock(t)} on YouTube` : "Watch on YouTube" });
function watch(t) {                                                                  // the player loads only after a tap; where a page may not embed it, a link does the job
  const v = tube, box = $("#tubeScreen"); audio.pause(); if (blocked) { box.replaceChildren(el("div", { className: "poster" }, el("b", { textContent: v.title }), outside(v, t))); return; }
  box.replaceChildren(el("iframe", { title: v.title, allow: "autoplay; encrypted-media; picture-in-picture; fullscreen", referrerPolicy: "strict-origin-when-cross-origin", allowFullscreen: true, src: `https://www.youtube-nocookie.com/embed/${v.id}?autoplay=1&playsinline=1&rel=0&start=${Math.floor(t || 0)}` })); box.dataset.t = t || 0;
}
document.addEventListener("securitypolicyviolation", (e) => { if (/frame|child|default/.test(e.effectiveDirective) && /youtube/.test(e.blockedURI) && !blocked) { blocked = true; watch(+$("#tubeScreen").dataset.t); } });
function pickTube(v) {
  tube = v; $$("#tubes button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === v.id));
  $("#tubeScreen").replaceChildren(el("button", { type: "button", className: "poster", "aria-label": `Play ${v.title}`, onclick: () => watch(0) }, el("b", { textContent: v.title }), el("span", { textContent: `${v.by} · ${clock(v.dur)}` }), el("i", { textContent: "▶ Play" })));
  $("#tubeChips").replaceChildren(...v.qa.map((q) => el("button", { type: "button", lang: q.l, "aria-pressed": "false", onclick: (e) => askTube(q, e.currentTarget) }, q.q, eng(q.qe), el("small", { textContent: TAG[q.l], lang: "en" }))));
  $("#tubeAnswer").replaceChildren(el("p", { className: "hint", textContent: "Pick a question to see the answer and where it was said." }));
}
function askTube(q, chip) {
  $$("#tubeChips button").forEach((b) => b.setAttribute("aria-pressed", b === chip)); const plain = (x) => x.replace(/ *(\[\d+\])+/g, "").replace(/\*+/g, "").replace(/[ \t]+\n/g, "\n").replace(/\n{2,}/g, "\n").replace(/^[-•] */gm, "• ").trim();
  $("#tubeAnswer").replaceChildren(el("p", { className: /\n[-•]/.test(q.a) ? "a list" : "a", lang: q.l, textContent: plain(q.a) }), q.ae ? eng(plain(q.ae)) : "", q.note ? el("p", { className: "note", textContent: q.note }) : "", ...q.t.length ? [el("div", { className: "jumps" }, ...q.t.map((t) => el("button", { type: "button", onclick: () => { watch(Math.max(0, t - .5)); if (innerWidth <= 860) $("#tubeScreen").scrollIntoView({ block: "center" }); } }, `▶ ${clock(t)}`))), el("p", { className: "note", textContent: "Tap a time to hear that moment." })] : []);
  const y = $("#tubeAnswer").getBoundingClientRect().top; if (y > innerHeight - 160) scrollBy({ top: y - innerHeight * .4, behavior: reduced ? "instant" : "smooth" });      // small screens: show that there is an answer now
}
$("#tubes").append(...TUBE.map((v) => el("button", { type: "button", "data-id": v.id, "aria-pressed": "false", onclick: () => pickTube(v) }, el("b", { textContent: v.short }), `${v.lang} · ${clock(v.dur)}`))); pickTube(TUBE[0]);
$("#linkForm").onsubmit = (e) => {
  e.preventDefault(); const url = $("#link").value.trim(), id = url.match(/(?:v=|youtu\.be\/|shorts\/|embed\/|live\/)([\w-]{11})/)?.[1], out = $("#linkOut"), known = TUBE.find((v) => v.id === id);
  if (!id) { out.replaceChildren(el("p", { textContent: "That doesn’t look like a YouTube link. It should look like https://www.youtube.com/watch?v=…" })); $("#link").focus(); return; }
  if (known) { out.replaceChildren(); pickTube(known); $("#tube").scrollIntoView({ block: "start" }); return; }
  out.replaceChildren(el("p", { textContent: PHONE ? "This video is new, so the app has to listen to it first. That needs a computer: set the app up there, then paste the link again." : "This video is new, so the app has to listen to it first. If it is running on this computer, continue there:" }), PHONE ? "" : el("a", { className: "btn dark", href: `http://127.0.0.1:8000/#add=${encodeURIComponent(`https://www.youtube.com/watch?v=${id}`)}`, textContent: "Open it in my app" }));
};

/* ------------------------------------------------ your own video: only when the app itself serves this page */
async function api(path, body) { const r = await fetch(path, body instanceof FormData ? { method: "POST", body } : body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}); const d = await r.json().catch(() => ({})); if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.status === 422 ? "That input doesn’t look right. Check it and try again." : `The app answered with error ${r.status}.`); return d; }
let mode = "ask"; const PH = { ask: "What is this video about?", find: "Words or an idea, such as: why he left college", sound: "A sound, such as: people laughing" };
let langs = {}; async function library(select) { const { videos } = await api("videos"), box = $("#library"); langs = Object.fromEntries(videos.map((v) => [v.id, v.language])); box.replaceChildren(...videos.filter((v) => v.status === "ready").map((v) => el("option", { value: v.id, textContent: v.title || v.id }))); const none = !box.options.length; if (none) box.append(el("option", { value: "", textContent: "Nothing yet. Add your first video above." })); if (select) box.value = select; $("#go").disabled = none; }
async function follow2(job, name) {
  const box = $("#job"), bar = $(".prog i"), say = (t) => { $("#jobText").textContent = t; }; box.hidden = false; $("#add").disabled = true;
  try { if (job.status !== "ready") for (;;) { const s = await api(job.status_url.replace(/^\//, "")); if (s.state === "SUCCESS") break; if (s.state === "FAILURE") throw new Error(s.error || "It could not process this video."); const p = s.percent || 0; bar.style.transform = `scaleX(${p / 100})`; say(s.state === "PENDING" ? "Waiting for its turn…" : `${(s.stage || "working").replace(/^./, (c) => c.toUpperCase())}, ${p}%${s.searchable_until_s ? `. You can already search the first ${clock(s.searchable_until_s)}.` : ""}`); await wait(900); }
    bar.style.transform = "scaleX(1)"; await library(job.video_id); say(`Done. ${name} is ready. Ask it something below.`); confetti(["✓", "●", "▮"], 24); $("#q").focus(); } catch (e) { say(`${e.message} Nothing was lost. You can try again.`); bar.style.transform = "scaleX(0)"; } finally { $("#add").disabled = false; }
}
const source = (h) => { const t = h.moment ?? h.start, text = h.quote || h.text || h.title || ""; const kids = [el("b", { textContent: `▶ ${clock(t)}` }), el("span", { textContent: text.length > 170 ? text.slice(0, 170) + "…" : text })]; return /^https:\/\//.test(h.link || "") ? el("a", { className: "src", href: h.link, target: "_blank", rel: "noopener" }, ...kids) : el("div", { className: "src" }, ...kids); };
/* English under what is on the page, one request for all of it */
const foreign = () => $$("#out .a, #out .src span").filter((x) => !x.closest(".tr") && !$(".tr", x) && /\p{L}{2}/u.test(x.textContent) && !/^\d+% sure$/.test(x.textContent));
function offer(video, q) { const l = langs[video]; $("#toEnNote").textContent = ""; $("#toEn").hidden = !((l && l !== "en") || /[^\x00-\x7f‘’“”…–—]/.test(q + ($("#out .a")?.textContent || ""))) || !foreign().length; }
$("#toEn").onclick = async (e) => { const b = e.currentTarget, note = $("#toEnNote"), at = foreign(); b.disabled = true; note.textContent = "Translating…"; try { const { lines } = await api("translate", { lines: at.map((x) => x.textContent.slice(0, 1500)) }); at.forEach((x, i) => x.append(el("span", { className: "tr", lang: "en", textContent: lines[i] }))); note.textContent = ""; b.hidden = true; } catch (x) { note.textContent = x.message; } finally { b.disabled = false; } };
async function ask(e) {
  e.preventDefault(); const q = $("#q").value.trim() || (mode === "ask" ? PH.ask : ""), video = $("#library").value, out = $("#out"), go = $("#go"); if (!q || !video) { $("#q").focus(); return; } go.disabled = true; $("#toEn").hidden = true; $("#toEnNote").textContent = ""; out.replaceChildren(el("p", { textContent: "Listening back…" }));
  try {
    if (mode === "find") { const r = await api("search-video", { query: q, video_id: video, top_k: 5 }); out.replaceChildren(...r.matches.map(source)); }
    else if (mode === "sound") { const r = await api("search-sound", { query: q, video_id: video, top_k: 5 }); out.replaceChildren(el("p", { textContent: r.note || `Listening for: ${r.listening_for.join(", ")}` }), ...r.matches.filter((m, i) => !i || m.score >= .1).map((m) => source({ ...m, quote: `${Math.round(m.score * 100)}% sure`, moment: m.start }))); }
    else { const r = await fetch("ask-video", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: q, video_id: video, stream: true }) });
      if (!r.ok || !r.headers.get("content-type")?.includes("event-stream")) { const d = await r.json().catch(() => ({})); if (!r.ok) throw new Error(d.detail || "The app could not answer."); out.replaceChildren(el("p", { textContent: d.answer || "No AI key is set, so here are the passages that match best." }), ...(d.sources || []).map(source)); return; }
      const p = el("p", { className: "a" }); out.replaceChildren(p); let sources = [], buf = ""; const dec = new TextDecoder(), rd = r.body.getReader(); let text = "";
      for (;;) { const { value, done } = await rd.read(); buf += dec.decode(value || new Uint8Array(), { stream: !done }); const parts = buf.split("\n\n"); buf = parts.pop(); for (const m of parts) { const ev = m.match(/^event: (.*)$/m)?.[1], data = JSON.parse(m.match(/^data: (.*)$/m)?.[1] ?? "null"); if (ev === "sources") sources = data; else if (ev === "token") { text += data; p.textContent = text; } else if (ev === "error") throw new Error(data); else if (ev === "done") out.append(...sources.filter((s) => data.cited.includes(s.n)).slice(0, 6).map(source)); } if (done) break; } }
  } catch (err) { out.replaceChildren(el("p", { textContent: `${err.message} Your question is still here, so you can try again.` })); } finally { go.disabled = false; offer(video, q); }
}
fetch("health").then((r) => r.json()).then(async (h) => {
  if (h.status !== "operational") return; $("#ownOff").hidden = true; $("#ownOn").hidden = false; $("#ownNote").textContent = "Connected to the app on this computer. Your audio stays here. Only questions and the passages that match go to the AI service you set up."; await library();
  const add = location.hash.match(/^#add=(.+)/)?.[1]; if (add) { $("#url").value = decodeURIComponent(add); $("#own").scrollIntoView({ block: "start" }); $("#url").focus(); }      // a link passed on by the public website
  $("#addForm").onsubmit = async (e) => { e.preventDefault(); const url = $("#url").value.trim(); if (!url) { $("#url").focus(); return; } try { await follow2(await api("process-youtube", { url }), "Your video"); } catch (x) { $("#job").hidden = false; $("#jobText").textContent = x.message; } };
  $("#file").onchange = async (e) => { const f = e.target.files[0]; if (!f) return; const d = new FormData(); d.append("file", f); $("#job").hidden = false; $("#jobText").textContent = "Sending the file…"; try { await follow2(await api("process-file", d), f.name); } catch (x) { $("#jobText").textContent = x.message; } e.target.value = ""; };
  const set = (m) => { mode = m; $("#q").placeholder = PH[m]; $$(".modes button").forEach((b) => b.setAttribute("aria-checked", b.dataset.m === m)); $("#go").textContent = m === "ask" ? "Ask" : "Find"; }; $$(".modes button").forEach((b) => { b.onclick = () => set(b.dataset.m); }); set("ask"); $("#askForm").onsubmit = ask;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition; if (SR) { const mic = $("#mic"); mic.hidden = false; let rec = null; mic.onclick = () => { if (rec) { rec.stop(); return; } rec = new SR(); rec.lang = navigator.language || "en-IN"; rec.interimResults = true; rec.onresult = (e) => { $("#q").value = [...e.results].map((r) => r[0].transcript).join(""); }; rec.onend = () => { rec = null; mic.classList.remove("on"); }; rec.onerror = (e) => { if (e.error !== "aborted") toast("The microphone is not available. You can type instead."); }; mic.classList.add("on"); rec.start(); }; }
}).catch(() => 0);
