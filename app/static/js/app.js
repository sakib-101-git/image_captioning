// Bilingual Image Caption Generation: page behaviour. Plain ES module, no dependencies.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const MAX_SIDE = 1024;                    // resize before upload (long side)
const MAX_UPLOAD = 10 * 1024 * 1024;
const TIMEOUT_MS = 60_000;
const LANG_LABEL = { en: "English", bn: "বাংলা" };
const MODEL_LABEL = { transformer: "Transformer", lstm: "LSTM" };
const MSG = {
  tooLarge: "That photo is too large. Try one under 10 MB.",
  server: "Something went wrong on our side. Please try again.",
  timeout: "That took too long. Please try again.",
  offline: "Could not reach the server. Check your connection and try again.",
};

// words skipped when choosing the first "noun-like" word to show attention for
const SKIP = {
  en: new Set(("a an the this that these those in on of at to into onto from by for with without and or but is are was " +
    "were be being while as near next under over behind front his her their its two three four five several some many " +
    "other another one young little small big large old tall long short black white brown red blue green yellow orange " +
    "pink purple gray grey dark light wet").split(" ")),
  bn: new Set(("একটি একজন একটা দুটি দুইটি দুজন তিনটি তিনজন কিছু অনেক এবং ও ছোট বড় লাল নীল সাদা কালো বাদামী বাদামি " +
    "হলুদ সবুজ গোলাপী গোলাপি কমলা ধূসর তরুণ যুবক").split(" ")),
};

const el = {
  tool: $("#try"), photo: $("#photo"), dropzone: $("#dropzone"), pick: $("#pick"), file: $("#file"),
  img: $("#img"), heat: $("#heat"), noPreview: $("#no-preview"), replace: $("#replace"),
  form: $("#controls"), action: $("#action"), go: $("#go"), goLabel: $(".go-label"), error: $("#error"),
  live: $("#result"), resultTpl: $("#result-tpl"), capTpl: $("#cap-tpl"),
};
const page = JSON.parse($("#page-data").textContent);
const availability = page.availability;

const state = {
  source: null,          // { blob, name } for uploads, { sampleId } for samples
  objectUrl: null,
  controller: null,
  result: null,          // last successful response
  view: null,            // nodes of the rendered result
  attnOn: false,         // remembered across results
  active: null,          // { lang, index } selected attention word
};

// ------------------------------------------------------------------ availability ("soon")

function applyAvailability() {
  const models = $$('input[name="model"]', el.form);
  for (const input of models) input.disabled = !Object.values(availability[input.value] || {}).some(Boolean);
  if ($('input[name="model"]:checked', el.form)?.disabled) {
    const ok = models.find((i) => !i.disabled);
    if (ok) ok.checked = true;
  }
  const av = availability[el.form.elements.model.value] || {};
  $("#lang-en").disabled = !av.en;
  $("#lang-bn").disabled = !av.bn;
  $("#lang-both").disabled = !(av.en && av.bn);
  const checked = $('input[name="lang"]:checked', el.form);
  if (!checked || checked.disabled) {
    const next = ["both", "en", "bn"].map((v) => $(`#lang-${v}`)).find((i) => !i.disabled);
    if (next) next.checked = true;
  }
  updateGo();
}

function updateGo() {
  const anyModel = $$('input[name="model"]', el.form).some((i) => !i.disabled);
  el.go.disabled = !state.source || !!state.controller || !anyModel;
}

// ------------------------------------------------------------------ choosing a photo

function showError(message) {
  el.error.textContent = message || "";
  el.error.hidden = !message;
}

function clearResult() {
  state.result = null;
  state.view = null;
  state.active = null;
  el.live.replaceChildren();
  setAttnClasses(false);
  clearHeat();
}

function setPhoto(url, alt, { objectUrl = false } = {}) {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = objectUrl ? url : null;
  el.noPreview.hidden = true;
  el.img.alt = alt;
  el.img.removeAttribute("lang");
  el.img.src = url;
  el.img.hidden = false;
  el.photo.dataset.state = "photo";
  el.replace.hidden = false;
}

function showNoPreview() {
  el.img.hidden = true;
  el.noPreview.hidden = false;
  el.photo.style.removeProperty("--ar");
}

function markSample(id) {
  for (const b of $$(".thumbs button")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
}

// Decode with an <img> (applies EXIF orientation in all current browsers), then downscale on a canvas.
async function prepareFile(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
  } catch {
    return { blob: file, url, decoded: false };        // e.g. HEIC in Chrome: let the server decide
  }
  const { naturalWidth: w, naturalHeight: h } = img;
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
  const keepOriginal = scale === 1 && file.size <= 2 * 1024 * 1024 && /^image\/(jpeg|png|webp)$/.test(file.type);
  if (keepOriginal) return { blob: file, url, decoded: true };

  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(w * scale));
  canvas.height = Math.max(1, Math.round(h * scale));
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff";                                // transparent PNGs: white, as on the server
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  URL.revokeObjectURL(url);
  if (!blob) return { blob: file, url: URL.createObjectURL(file), decoded: true };
  return { blob, url: URL.createObjectURL(blob), decoded: true };
}

async function chooseFile(file) {
  if (!file) return;
  state.controller?.abort();
  showError("");
  clearResult();
  markSample(null);
  const prepared = await prepareFile(file);
  if (prepared.blob.size > MAX_UPLOAD) {
    URL.revokeObjectURL(prepared.url);
    showError(MSG.tooLarge);
    return;
  }
  state.source = { blob: prepared.blob, name: prepared.blob === file ? file.name : "photo.jpg" };
  setPhoto(prepared.url, "Your photo", { objectUrl: true });
  if (!prepared.decoded) showNoPreview();
  updateGo();
  updateStickyBar();
}

function chooseSample(button) {
  state.controller?.abort();
  showError("");
  clearResult();
  markSample(button.dataset.id);
  state.source = { sampleId: button.dataset.id };
  setPhoto(button.dataset.url, button.dataset.alt);
  updateGo();
  updateStickyBar();
}

// ------------------------------------------------------------------ generating

function sentence(text, lang) {
  if (!text) return "";
  return lang === "bn" ? `${text}।` : `${text[0].toUpperCase()}${text.slice(1)}.`;
}

function capBlock(lang) {
  const node = el.capTpl.content.firstElementChild.cloneNode(true);
  node.dataset.lang = lang;
  const label = $(".label", node);
  label.textContent = LANG_LABEL[lang];
  if (lang === "bn") label.lang = "bn";
  return node;
}

function showSkeleton(langs) {
  const view = el.resultTpl.content.firstElementChild.cloneNode(true);
  $(".caps", view).replaceChildren(...langs.map((lang) => {
    const node = capBlock(lang);
    $(".copy", node).hidden = true;
    const sk = document.createElement("div");
    sk.className = "sk";
    sk.setAttribute("aria-hidden", "true");
    sk.append(document.createElement("span"), document.createElement("span"));
    $(".cap", node).replaceWith(sk);
    return node;
  }));
  $(".meta", view).textContent = "Generating";
  el.live.replaceChildren(view);
  el.live.setAttribute("aria-busy", "true");
}

function setBusy(busy) {
  el.go.classList.toggle("busy", busy);
  el.goLabel.textContent = busy ? "Generating…" : "Generate caption";
  updateGo();
}

async function generate(event) {
  event?.preventDefault();
  if (!state.source || state.controller) return;
  const lang = el.form.elements.lang.value;
  const model = el.form.elements.model.value;
  const langs = lang === "both" ? ["en", "bn"] : [lang];

  const body = new FormData();
  body.set("lang", lang);
  body.set("model", model);
  body.set("attention", model === "transformer" ? "1" : "0");
  if (state.source.sampleId) body.set("sample", state.source.sampleId);
  else body.set("image", state.source.blob, state.source.name);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort("timeout"), TIMEOUT_MS);
  state.controller = controller;
  showError("");
  clearHeat();
  setAttnClasses(false);
  setBusy(true);
  showSkeleton(langs);

  try {
    const res = await fetch("/api/caption", { method: "POST", body, signal: controller.signal });
    let data = null;
    try { data = await res.json(); } catch { /* not JSON, e.g. a proxy error page */ }
    if (!res.ok || !data || !data.captions) {
      throw new Error(data?.error || (res.status === 413 ? MSG.tooLarge : MSG.server));
    }
    renderResult(data, langs);
  } catch (err) {
    if (controller.signal.aborted && controller.signal.reason !== "timeout") {
      // replaced by a newer photo; nothing to report
    } else {
      clearResult();
      showError(controller.signal.reason === "timeout" ? MSG.timeout : err instanceof TypeError ? MSG.offline : err.message);
    }
  } finally {
    clearTimeout(timer);
    if (state.controller === controller) state.controller = null;
    el.live.setAttribute("aria-busy", "false");
    setBusy(false);
  }
}

function renderResult(data, langs) {
  state.result = data;
  state.active = null;
  const view = el.resultTpl.content.firstElementChild.cloneNode(true);
  const blocks = langs.filter((l) => data.captions[l] !== undefined).map((lang) => {
    const node = capBlock(lang);
    const cap = $(".cap", node);
    cap.lang = lang;
    cap.dataset.plain = sentence(data.captions[lang], lang);
    cap.textContent = cap.dataset.plain;
    const copy = $(".copy", node);
    copy.setAttribute("aria-label", `Copy ${lang === "bn" ? "Bangla" : "English"} caption`);
    copy.addEventListener("click", () => copyText(copy, cap.dataset.plain));
    return node;
  });
  $(".caps", view).replaceChildren(...blocks);
  const name = MODEL_LABEL[data.model] || data.model;
  $(".meta", view).textContent = `${name} · beam ${page.beam} · ${Number(data.ms).toLocaleString("en")} ms`;

  const sw = $(".switch", view);
  const attn = $(".attn", view);
  sw.hidden = !data.attention;
  attn.checked = state.attnOn;
  attn.addEventListener("change", () => { state.attnOn = attn.checked; setAttention(attn.checked); });

  // the caption becomes the photo's alt text
  const altLang = data.captions.en ? "en" : langs[0];
  el.img.alt = sentence(data.captions[altLang], altLang);
  if (altLang === "bn") el.img.lang = "bn"; else el.img.removeAttribute("lang");

  el.live.replaceChildren(view);
  state.view = view;
  if (data.attention && state.attnOn) setAttention(true);
}

async function copyText(button, text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed"; area.style.opacity = "0";
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  button.textContent = "Copied";
  clearTimeout(button._t);
  button._t = setTimeout(() => { button.textContent = "Copy"; }, 1600);
}

// ------------------------------------------------------------------ attention

function setAttnClasses(on) {
  el.photo.classList.toggle("attn", on);
  el.tool.classList.toggle("attn-on", on);
  updateStickyBar();
}

function setAttention(on) {
  const att = state.result?.attention;
  const active = on && !!att;
  setAttnClasses(active);
  for (const node of $$(".cap-block", el.live)) {
    const lang = node.dataset.lang;
    const cap = $(".cap", node);
    if (active && att[lang]) renderWords(cap, lang, att[lang].words);
    else cap.textContent = cap.dataset.plain;
  }
  if (active) {
    const first = state.result.captions.en !== undefined && att.en ? "en" : Object.keys(att)[0];
    const words = att[first].words;
    let index = words.findIndex((w) => !SKIP[first]?.has(w.toLowerCase()));
    if (index < 0) index = 0;
    selectWord(first, index, { focus: false });
  } else {
    state.active = null;
    clearHeat();
  }
}

function renderWords(cap, lang, words) {
  const frag = document.createDocumentFragment();
  words.forEach((w, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "w";
    b.dataset.index = String(i);
    b.textContent = i === 0 && lang === "en" ? w[0].toUpperCase() + w.slice(1) : w;
    b.setAttribute("aria-pressed", "false");
    b.tabIndex = -1;
    frag.append(b);
    if (i < words.length - 1) frag.append(" ");
  });
  frag.append(lang === "bn" ? "।" : ".");
  cap.replaceChildren(frag);
}

function selectWord(lang, index, { focus = true } = {}) {
  state.active = { lang, index };
  for (const node of $$(".cap-block", el.live)) {
    const words = $$(".w", node);
    words.forEach((b) => {
      const on = node.dataset.lang === lang && Number(b.dataset.index) === index;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
      b.tabIndex = -1;
    });
    // one tab stop per caption: the selected word, or the first word
    const pressed = words.find((b) => b.classList.contains("on"));
    if (words.length) (pressed || words[0]).tabIndex = 0;
    if (focus && pressed) pressed.focus();
  }
  drawHeat(state.result.attention[lang].maps[index]);
}

function wordAt(target) {
  const b = target.closest?.(".w");
  return b ? { b, lang: b.closest(".cap-block").dataset.lang, index: Number(b.dataset.index) } : null;
}

el.live.addEventListener("click", (e) => {
  const w = wordAt(e.target);
  if (w) selectWord(w.lang, w.index);
});
el.live.addEventListener("pointerover", (e) => {
  const w = wordAt(e.target);
  if (w && e.pointerType === "mouse") drawHeat(state.result.attention[w.lang].maps[w.index]);
});
el.live.addEventListener("pointerout", (e) => {
  if (e.pointerType !== "mouse" || !wordAt(e.target) || wordAt(e.relatedTarget || document.body)) return;
  const a = state.active;
  if (a) drawHeat(state.result.attention[a.lang].maps[a.index]);
});
el.live.addEventListener("keydown", (e) => {
  const w = wordAt(e.target);
  if (!w) return;
  const words = $$(".w", w.b.closest(".cap-block"));
  const next = { ArrowRight: w.index + 1, ArrowDown: w.index + 1, ArrowLeft: w.index - 1, ArrowUp: w.index - 1, Home: 0, End: words.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  selectWord(w.lang, Math.max(0, Math.min(words.length - 1, next)));
});

// Heatmap as in the reference: a dark veil over the photo, cleared and tinted clay where the model looked.
const CLAY = [217, 119, 87];
const off = document.createElement("canvas");
off.width = off.height = 112;
let currentMap = null;

// bilinear sample of the 7x7 grid at cell centres
function sample7(map, x, y) {
  const gx = Math.min(6, Math.max(0, x * 7 - 0.5));
  const gy = Math.min(6, Math.max(0, y * 7 - 0.5));
  const x0 = Math.floor(gx), y0 = Math.floor(gy);
  const x1 = Math.min(6, x0 + 1), y1 = Math.min(6, y0 + 1);
  const tx = gx - x0, ty = gy - y0;
  const a = map[y0 * 7 + x0], b = map[y0 * 7 + x1], c = map[y1 * 7 + x0], d = map[y1 * 7 + x1];
  return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

// where the photo is drawn inside the well (object-fit: contain)
function contentRect(cw, ch) {
  const iw = el.img.naturalWidth, ih = el.img.naturalHeight;
  if (!iw || !ih) return { x: 0, y: 0, w: cw, h: ch };
  const s = Math.min(cw / iw, ch / ih);
  const w = iw * s, h = ih * s;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h };
}

function drawHeat(map) {
  currentMap = map;
  const W = off.width, H = off.height;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = Math.max(0, Math.min(1, sample7(map, (x + 0.5) / W, (y + 0.5) / H)));
      const i = (y * W + x) * 4;
      img.data[i] = CLAY[0]; img.data[i + 1] = CLAY[1]; img.data[i + 2] = CLAY[2];
      img.data[i + 3] = Math.round(Math.pow(v, 1.15) * 200);
    }
  }
  octx.putImageData(img, 0, 0);

  const box = el.photo.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, Math.round(box.width * dpr)), ch = Math.max(1, Math.round(box.height * dpr));
  if (el.heat.width !== cw || el.heat.height !== ch) { el.heat.width = cw; el.heat.height = ch; }
  const r = contentRect(cw, ch);
  const ctx = el.heat.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.fillStyle = "rgba(20, 20, 19, .42)";                   // soft veil over the photo
  ctx.fillRect(r.x, r.y, r.w, r.h);
  ctx.globalCompositeOperation = "destination-out";          // clear the veil where it looked
  ctx.drawImage(off, r.x, r.y, r.w, r.h);
  ctx.globalCompositeOperation = "source-over";              // warm clay tint
  ctx.globalAlpha = 0.7;
  ctx.drawImage(off, r.x, r.y, r.w, r.h);
  ctx.globalAlpha = 1;
}

function clearHeat() {
  currentMap = null;
  el.heat.getContext("2d").clearRect(0, 0, el.heat.width, el.heat.height);
}

new ResizeObserver(() => { if (currentMap) drawHeat(currentMap); }).observe(el.photo);

// ------------------------------------------------------------------ phones: sticky Generate bar
// Appears only after the button has scrolled out of view upwards, while the tool card is still on screen.

const narrow = window.matchMedia("(max-width: 900px)");
let barFrame = 0;

function updateStickyBar() {
  barFrame = 0;
  let stuck = false;
  if (narrow.matches && state.source && !el.tool.classList.contains("attn-on")) {
    const action = el.action.getBoundingClientRect();     // the wrapper keeps the button's place in the page
    const tool = el.tool.getBoundingClientRect();
    stuck = action.bottom < 0 && tool.bottom > 140;        // scrolled past the button, card still on screen
  }
  el.action.classList.toggle("stuck", stuck);
}
const scheduleBar = () => { if (!barFrame) barFrame = requestAnimationFrame(updateStickyBar); };
window.addEventListener("scroll", scheduleBar, { passive: true });
window.addEventListener("resize", scheduleBar);
narrow.addEventListener("change", scheduleBar);

// ------------------------------------------------------------------ wiring

el.pick.addEventListener("click", (e) => { e.stopPropagation(); el.file.click(); });
el.dropzone.addEventListener("click", () => el.file.click());
el.replace.addEventListener("click", () => el.file.click());
el.file.addEventListener("change", () => {
  const f = el.file.files?.[0];
  el.file.value = "";                            // allow choosing the same file again
  chooseFile(f);
});

for (const b of $$(".thumbs button")) b.addEventListener("click", () => chooseSample(b));

// drag and drop onto the photo well; ignore drops elsewhere instead of navigating away
let dragDepth = 0;
el.photo.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; el.photo.classList.add("dragging"); });
el.photo.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; el.photo.classList.remove("dragging"); } });
el.photo.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
el.photo.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  el.photo.classList.remove("dragging");
  chooseFile(e.dataTransfer.files?.[0]);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

// paste a photo from the clipboard
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.kind === "file" && i.type.startsWith("image/"));
  if (item) chooseFile(item.getAsFile());
});

el.img.addEventListener("error", () => { if (el.photo.dataset.state === "photo" && el.img.getAttribute("src")) showNoPreview(); });
el.img.addEventListener("load", () => {
  const { naturalWidth: w, naturalHeight: h } = el.img;
  // the well follows the photo's shape, within sensible limits; the photo itself is never cropped
  if (w && h) el.photo.style.setProperty("--ar", String(Math.min(451 / 300, Math.max(0.8, w / h))));
});

el.form.addEventListener("change", (e) => { if (e.target.name === "model") applyAvailability(); });
el.form.addEventListener("submit", generate);

applyAvailability();
