// Bilingual Image Caption Generation: page behaviour. Plain ES module, no dependencies.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const MAX_SIDE = 1024;                    // resize before upload (long side)
const MAX_UPLOAD = 10 * 1024 * 1024;
const TIMEOUT_MS = 60_000;
const LANG_LABEL = { en: "English", bn: "বাংলা" };
const MODEL_LABEL = { transformer: "Transformer", lstm: "LSTM" };

// words skipped when choosing the first "noun-like" word to show attention for
const SKIP = {
  en: new Set(("a an the this that these those in on of at to into onto from by for with without and or but is are was " +
    "were be being while as near next under over behind front his her their its two three four five several some many " +
    "other another one young little small big large old tall long short black white brown red blue green yellow orange " +
    "pink purple gray grey dark light wet").split(" ")),
  bn: new Set(("একটি একজন একটা দুটি দুইটি দুজন তিনটি তিনজন কিছু অনেক এবং ও একটি ছোট বড় লাল নীল সাদা কালো বাদামী বাদামি " +
    "হলুদ সবুজ গোলাপী গোলাপি কমলা ধূসর তরুণ যুবক").split(" ")),
};

const el = {
  stage: $("#stage"), dropzone: $("#dropzone"), pick: $("#pick"), file: $("#file"),
  frame: $("#frame"), photo: $("#photo"), heat: $("#heat"),
  photoActions: $("#photo-actions"), replace: $("#replace"),
  form: $("#controls"), go: $("#go"), goLabel: $(".go-label"), error: $("#error"),
  result: $("#result"), captions: $("#captions"), meta: $("#meta"),
  attnRow: $("#attn-row"), attn: $("#attn"), tpl: $("#caption-tpl"),
};

const availability = JSON.parse($("#availability").textContent);

const state = {
  source: null,          // { blob, name } for uploads, { sampleId } for samples
  previewUrl: null,
  controller: null,
  result: null,          // last successful response
  active: null,          // { lang, index } selected attention word
};

// ------------------------------------------------------------------ availability ("coming soon")

function applyAvailability() {
  const model = el.form.elements.model.value;
  for (const input of $$('input[name="model"]', el.form)) {
    input.disabled = !Object.values(availability[input.value] || {}).some(Boolean);
  }
  if ($(`#model-${model}`).disabled) {
    const firstOk = $$('input[name="model"]', el.form).find((i) => !i.disabled);
    if (firstOk) firstOk.checked = true;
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
  el.error.textContent = message;
  el.error.hidden = !message;
}

function clearResult() {
  state.result = null;
  state.active = null;
  el.result.hidden = true;
  el.captions.replaceChildren();
  el.meta.textContent = "";
  el.attnRow.hidden = true;
  document.body.classList.remove("attn-on");
  clearHeat();
}

function setPreview(url, alt, { revoke = true } = {}) {
  if (state.previewUrl && revoke) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = url.startsWith("blob:") ? url : null;
  el.frame.classList.remove("no-preview");
  el.frame.querySelector(".no-preview-text")?.remove();
  el.photo.alt = alt;
  el.photo.removeAttribute("lang");
  el.photo.src = url;
  el.stage.dataset.state = "photo";
  el.frame.hidden = false;
  el.photoActions.hidden = false;
  document.body.classList.add("has-photo");
}

function showNoPreview() {
  el.frame.classList.add("no-preview");
  if (!el.frame.querySelector(".no-preview-text")) {
    const p = document.createElement("figcaption");
    p.className = "no-preview-text";
    p.textContent = "Preview not available for this file.";
    el.frame.append(p);
  }
}

function abortRunning() {
  if (state.controller) state.controller.abort();
}

function markSample(id) {
  for (const b of $$(".sample")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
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
  abortRunning();
  showError("");
  clearResult();
  markSample(null);
  const prepared = await prepareFile(file);
  if (prepared.blob.size > MAX_UPLOAD) {
    URL.revokeObjectURL(prepared.url);
    showError("That photo is too large. Try one under 10 MB.");
    return;
  }
  state.source = { blob: prepared.blob, name: prepared.blob === file ? file.name : "photo.jpg" };
  setPreview(prepared.url, "Your photo");
  if (!prepared.decoded) showNoPreview();
  updateGo();
}

function chooseSample(button) {
  abortRunning();
  showError("");
  clearResult();
  markSample(button.dataset.id);
  state.source = { sampleId: button.dataset.id };
  setPreview(button.dataset.url, button.dataset.alt);
  updateGo();
}

// ------------------------------------------------------------------ generating

function sentence(text, lang) {
  if (!text) return "";
  return lang === "bn" ? `${text}।` : `${text[0].toUpperCase()}${text.slice(1)}.`;
}

function showSkeleton(langs) {
  el.captions.replaceChildren(...langs.map((lang) => {
    const node = el.tpl.content.firstElementChild.cloneNode(true);
    fillHead(node, lang);
    node.querySelector(".copy").hidden = true;
    const sk = document.createElement("div");
    sk.className = "skeleton";
    sk.setAttribute("aria-hidden", "true");
    sk.append(document.createElement("span"), document.createElement("span"));
    node.querySelector(".caption-text").replaceWith(sk);
    return node;
  }));
  el.meta.textContent = "";
  el.attnRow.hidden = true;
  el.result.hidden = false;
  el.result.setAttribute("aria-busy", "true");
}

function fillHead(node, lang) {
  const label = node.querySelector(".caption-lang");
  label.textContent = LANG_LABEL[lang];
  if (lang === "bn") label.lang = "bn";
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
  document.body.classList.remove("attn-on");
  setBusy(true);
  showSkeleton(langs);

  try {
    const res = await fetch("/api/caption", { method: "POST", body, signal: controller.signal });
    let data = null;
    try { data = await res.json(); } catch { /* not JSON, e.g. a proxy error page */ }
    if (!res.ok || !data || !data.captions) {
      throw new Error(data?.error || (res.status === 413
        ? "That photo is too large. Try one under 10 MB."
        : "Something went wrong on our side. Please try again."));
    }
    renderResult(data, langs);
  } catch (err) {
    if (controller.signal.aborted && controller.signal.reason !== "timeout") {
      // replaced by a newer photo; nothing to report
    } else {
      clearResult();
      showError(controller.signal.reason === "timeout"
        ? "That took too long. Please try again."
        : err instanceof TypeError ? "Could not reach the server. Check your connection and try again." : err.message);
    }
  } finally {
    clearTimeout(timer);
    if (state.controller === controller) state.controller = null;
    el.result.setAttribute("aria-busy", "false");
    setBusy(false);
  }
}

function renderResult(data, langs) {
  state.result = data;
  state.active = null;
  const nodes = langs.filter((l) => data.captions[l] !== undefined).map((lang) => {
    const node = el.tpl.content.firstElementChild.cloneNode(true);
    node.dataset.lang = lang;
    fillHead(node, lang);
    const text = node.querySelector(".caption-text");
    text.lang = lang;
    text.textContent = sentence(data.captions[lang], lang);
    const copy = node.querySelector(".copy");
    copy.setAttribute("aria-label", `Copy ${lang === "bn" ? "Bangla" : "English"} caption`);
    copy.addEventListener("click", () => copyText(copy, text.dataset.plain || text.textContent));
    text.dataset.plain = text.textContent;
    return node;
  });
  el.captions.replaceChildren(...nodes);
  el.meta.textContent = `${MODEL_LABEL[data.model] || data.model} · ${Number(data.ms).toLocaleString("en")} ms`;

  // the caption becomes the photo's alt text
  const altLang = data.captions.en ? "en" : langs[0];
  el.photo.alt = sentence(data.captions[altLang], altLang);
  if (altLang === "bn") el.photo.lang = "bn"; else el.photo.removeAttribute("lang");

  el.attnRow.hidden = !data.attention;
  el.result.hidden = false;
  el.result.classList.remove("reveal");
  void el.result.offsetWidth;                    // restart the reveal animation
  el.result.classList.add("reveal");
  if (data.attention && el.attn.checked) setAttention(true);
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
  const label = button.querySelector(".copy-label");
  button.classList.add("copied");
  label.textContent = "Copied";
  clearTimeout(button._t);
  button._t = setTimeout(() => { button.classList.remove("copied"); label.textContent = "Copy"; }, 1600);
}

// ------------------------------------------------------------------ attention

function setAttention(on) {
  const att = state.result?.attention;
  document.body.classList.toggle("attn-on", on && !!att);
  for (const node of $$(".caption", el.captions)) {
    const lang = node.dataset.lang;
    const text = node.querySelector(".caption-text");
    if (on && att?.[lang]) renderChips(text, lang, att[lang].words);
    else text.textContent = text.dataset.plain;
  }
  if (on && att) {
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

function renderChips(text, lang, words) {
  const frag = document.createDocumentFragment();
  words.forEach((w, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "word";
    b.dataset.index = String(i);
    b.textContent = i === 0 && lang === "en" ? w[0].toUpperCase() + w.slice(1) : w;
    b.setAttribute("aria-pressed", "false");
    b.tabIndex = -1;
    frag.append(b);
    if (i < words.length - 1) frag.append(" ");
  });
  frag.append(lang === "bn" ? "।" : ".");
  text.replaceChildren(frag);
}

function selectWord(lang, index, { focus = true } = {}) {
  state.active = { lang, index };
  for (const b of $$(".word", el.captions)) {
    const on = b.closest(".caption").dataset.lang === lang && Number(b.dataset.index) === index;
    b.setAttribute("aria-pressed", String(on));
    b.tabIndex = -1;
  }
  // one tab stop per caption: the selected word, or the first word
  for (const node of $$(".caption", el.captions)) {
    const words = $$(".word", node);
    const pressed = words.find((b) => b.getAttribute("aria-pressed") === "true");
    if (words.length) (pressed || words[0]).tabIndex = 0;
    if (focus && pressed) pressed.focus();
  }
  drawHeat(state.result.attention[lang].maps[index]);
}

function previewWord(lang, index) {
  const map = state.result?.attention?.[lang]?.maps[index];
  if (map) drawHeat(map);
}

function restoreActive() {
  const a = state.active;
  if (a) drawHeat(state.result.attention[a.lang].maps[a.index]);
}

el.captions.addEventListener("click", (e) => {
  const b = e.target.closest(".word");
  if (b) selectWord(b.closest(".caption").dataset.lang, Number(b.dataset.index));
});
el.captions.addEventListener("pointerover", (e) => {
  const b = e.target.closest(".word");
  if (b && e.pointerType === "mouse") previewWord(b.closest(".caption").dataset.lang, Number(b.dataset.index));
});
el.captions.addEventListener("pointerout", (e) => {
  if (e.pointerType === "mouse" && e.target.closest(".word") && !e.relatedTarget?.closest?.(".word")) restoreActive();
});
el.captions.addEventListener("keydown", (e) => {
  const b = e.target.closest(".word");
  if (!b) return;
  const words = $$(".word", b.closest(".caption"));
  const i = words.indexOf(b);
  const next = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: words.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  const j = Math.max(0, Math.min(words.length - 1, next));
  selectWord(b.closest(".caption").dataset.lang, j);
});

// Warm colour ramp (no rainbow): transparent -> amber -> clay. Low-attention areas get a soft veil.
const RAMP = [
  [0.00, [246, 214, 160], 0.00],
  [0.30, [240, 190, 120], 0.20],
  [0.65, [230, 132, 72], 0.50],
  [1.00, [204, 82, 44], 0.68],
];
const VEIL = [24, 22, 18];

function ramp(v) {
  for (let k = 1; k < RAMP.length; k++) {
    const [p1, c1, a1] = RAMP[k];
    const [p0, c0, a0] = RAMP[k - 1];
    if (v <= p1) {
      const t = (v - p0) / (p1 - p0);
      return [c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t, a0 + (a1 - a0) * t];
    }
  }
  const last = RAMP[RAMP.length - 1];
  return [...last[1], last[2]];
}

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

const off = document.createElement("canvas");
off.width = off.height = 112;
let currentMap = null;

function drawHeat(map) {
  currentMap = map;
  const W = off.width, H = off.height;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = sample7(map, (x + 0.5) / W, (y + 0.5) / H);
      const [r, g, b, aw] = ramp(v);
      const av = 0.45 * Math.pow(1 - v, 1.4);               // veil over what it ignored
      const a = aw + av * (1 - aw);
      const i = (y * W + x) * 4;
      img.data[i] = (r * aw + VEIL[0] * av * (1 - aw)) / (a || 1);
      img.data[i + 1] = (g * aw + VEIL[1] * av * (1 - aw)) / (a || 1);
      img.data[i + 2] = (b * aw + VEIL[2] * av * (1 - aw)) / (a || 1);
      img.data[i + 3] = a * 255;
    }
  }
  octx.putImageData(img, 0, 0);

  const rect = el.photo.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, Math.round(rect.width * dpr)), ch = Math.max(1, Math.round(rect.height * dpr));
  if (el.heat.width !== cw || el.heat.height !== ch) { el.heat.width = cw; el.heat.height = ch; }
  const ctx = el.heat.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, cw, ch);
}

function clearHeat() {
  currentMap = null;
  const ctx = el.heat.getContext("2d");
  ctx.clearRect(0, 0, el.heat.width, el.heat.height);
}

new ResizeObserver(() => { if (currentMap) drawHeat(currentMap); }).observe(el.photo);

// ------------------------------------------------------------------ wiring

el.pick.addEventListener("click", (e) => { e.stopPropagation(); el.file.click(); });
el.dropzone.addEventListener("click", () => el.file.click());
el.replace.addEventListener("click", () => el.file.click());
el.file.addEventListener("change", () => {
  const f = el.file.files?.[0];
  el.file.value = "";                            // allow choosing the same file again
  chooseFile(f);
});

for (const b of $$(".sample")) b.addEventListener("click", () => chooseSample(b));

// drag and drop anywhere on the photo area; ignore drops elsewhere instead of navigating away
let dragDepth = 0;
el.stage.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; el.stage.classList.add("dragging"); });
el.stage.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; el.stage.classList.remove("dragging"); } });
el.stage.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
el.stage.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  el.stage.classList.remove("dragging");
  chooseFile(e.dataTransfer.files?.[0]);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

// paste a photo from the clipboard
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.kind === "file" && i.type.startsWith("image/"));
  if (item) chooseFile(item.getAsFile());
});

el.photo.addEventListener("error", () => { if (el.stage.dataset.state === "photo") showNoPreview(); });
el.photo.addEventListener("load", () => {
  const { naturalWidth: w, naturalHeight: h } = el.photo;
  if (w && h) el.frame.style.setProperty("--ar", String(w / h));
});

el.form.addEventListener("change", (e) => { if (e.target.name === "model") applyAvailability(); });
el.form.addEventListener("submit", generate);
el.attn.addEventListener("change", () => setAttention(el.attn.checked));

applyAvailability();
