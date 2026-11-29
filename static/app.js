"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = v => (v * 100).toFixed(1) + "%";
let fields = [], metricsCache = null;

/* Tabs */
document.querySelectorAll(".bottomnav button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + name));
  document.querySelectorAll(".bottomnav button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  window.scrollTo({ top: 0 });
  if (name === "perf") loadPerf();
}

/* Form built from the server schema so the rules live in one place */
async function buildForm() {
  const form = $("#form");
  try {
    const res = await fetch("/api/schema");
    fields = (await res.json()).fields;
  } catch (e) {
    form.innerHTML = '<div class="warn">Could not load the form. Check your connection and reload.</div>';
    return;
  }
  const groups = [...new Set(fields.map(f => f.group))];
  form.innerHTML = groups.map(g => `<fieldset><legend>${esc(g)}</legend><div class="grid">` +
    fields.filter(f => f.group === g).map(fieldHtml).join("") + `</div></fieldset>`).join("") +
    `<div class="actions"><button class="btn primary" type="submit" id="go">Classify</button>
     <button class="btn secondary" type="button" id="reset">Reset</button></div>`;
  form.addEventListener("submit", onSubmit);
  $("#reset").addEventListener("click", () => { form.reset(); fillDefaults(); $("#result").hidden = true; clearErrors(); });
  fillDefaults();
}
function fieldHtml(f) {
  const id = "f_" + f.name;
  let control;
  if (f.kind === "choice") {
    control = `<select id="${id}" name="${f.name}" required><option value="">Select an option</option>` +
      f.options.map(o => `<option value="${esc(o)}">${esc(o)}</option>`).join("") + `</select>`;
  } else {
    const step = f.kind === "float" ? "0.1" : "1";
    control = `<input id="${id}" name="${f.name}" type="number" inputmode="${f.kind === "float" ? "decimal" : "numeric"}" min="${f.min}" max="${f.max}" step="${step}" required>`;
  }
  const hint = f.training_range ? `${esc(f.help)} Training range: ${f.training_range[0]} to ${f.training_range[1]}.` : esc(f.help);
  return `<div class="field" id="w_${f.name}"><label for="${id}">${esc(f.label)}</label>${control}<span class="hint">${hint}</span><span class="err" id="e_${f.name}" role="alert"></span></div>`;
}
function fillDefaults() { fields.forEach(f => { if (f.kind !== "choice") $("#f_" + f.name).value = f.default; }); }
function clearErrors() { document.querySelectorAll(".field").forEach(w => w.classList.remove("invalid")); document.querySelectorAll(".err").forEach(e => e.textContent = ""); }
function showErrors(errors) {
  clearErrors();
  let first = null;
  Object.entries(errors).forEach(([name, msg]) => {
    const w = $("#w_" + name); if (!w) return;
    w.classList.add("invalid"); $("#e_" + name).textContent = msg; first = first || w;
  });
  if (first) first.scrollIntoView({ behavior: "smooth", block: "center" });
}

async function onSubmit(ev) {
  ev.preventDefault();
  clearErrors();
  const payload = {};
  fields.forEach(f => { payload[f.name] = $("#f_" + f.name).value; });
  const btn = $("#go"); btn.disabled = true; btn.textContent = "Classifying...";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (res.status === 422) { showErrors(data.errors); return; }
    if (!res.ok) throw new Error(data.error || "Prediction failed");
    await renderResult(data, payload);
  } catch (e) {
    $("#result").hidden = false;
    $("#result").innerHTML = `<div class="warn">Something went wrong: ${esc(e.message)}. Please try again.</div>`;
  } finally { btn.disabled = false; btn.textContent = "Classify"; }
}

async function getMetrics() {
  if (!metricsCache) metricsCache = await (await fetch("/api/metrics")).json();
  return metricsCache;
}
async function renderResult(data, inputs) {
  const m = await getMetrics();
  const bars = Object.entries(data.probabilities).map(([label, p]) =>
    `<div class="bar"><div class="row"><span>${esc(label)}</span><b>${Math.round(p * 100)}%</b></div><div class="track"><div class="fill" style="width:${p * 100}%"></div></div></div>`).join("");
  const warns = data.warnings.map(w => `<div class="warn">${esc(w)}</div>`).join("");
  const rows = fields.map(f => `<tr><td class="rowh">${esc(f.label)}</td><td>${esc(inputs[f.name])}</td></tr>`).join("");
  const box = $("#result");
  box.hidden = false;
  box.innerHTML = `<div class="card main"><div class="small">Predicted class</div><div class="big">${esc(data.label)}</div></div>
    <div class="warn"><b>Read this first.</b> On held-out test data this model reached ${pct(m.accuracy)} accuracy, while always guessing the more common class would reach ${pct(m.baseline)}. Its predictions are no better than chance and must not be relied on.</div>
    ${warns}<div class="card"><b>Class probabilities</b>${bars}<div class="small">From the model's nearest-neighbour votes. Not clinical risk estimates.</div></div>
    <div class="card"><b>Submitted information</b><div class="scroll"><table><tbody>${rows}</tbody></table></div></div>`;
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* Performance tab */
async function loadPerf() {
  const el = $("#perf");
  if (el.dataset.loaded) return;
  try {
    const m = await getMetrics();
    const cm = m.confusion_matrix;
    const cmp = [...m.comparison].sort((a, b) => b.cv_f1 - a.cv_f1).map(c =>
      `<div class="bar"><div class="row"><span>${esc(c.model)}</span><b>${c.cv_f1.toFixed(3)}</b></div><div class="track"><div class="fill" style="width:${c.cv_f1 * 100}%"></div></div></div>`).join("");
    const pcr = m.per_class.map(c => `<tr><td class="rowh">${esc(c.label)}</td><td>${c.precision.toFixed(4)}</td><td>${c.recall.toFixed(4)}</td><td>${c.f1.toFixed(4)}</td><td>${c.support}</td></tr>`).join("");
    el.innerHTML = `<p>Selected algorithm: <b>${esc(m.model_name)}</b>. All figures come from the 100 patients held back from training.</p>
      <div class="tiles"><div class="tile"><div class="v">${pct(m.accuracy)}</div><div class="l">Accuracy</div></div>
      <div class="tile bad"><div class="v">${pct(m.baseline)}</div><div class="l">Majority baseline</div></div>
      <div class="tile"><div class="v">${pct(m.precision_macro)}</div><div class="l">Precision (macro)</div></div>
      <div class="tile"><div class="v">${pct(m.recall_macro)}</div><div class="l">Recall (macro)</div></div>
      <div class="tile"><div class="v">${pct(m.f1_macro)}</div><div class="l">F1 (macro)</div></div></div>
      <h2>Confusion matrix</h2><div class="scroll"><table><thead><tr><th></th><th>Predicted: no disease</th><th>Predicted: disease</th></tr></thead><tbody>
      <tr><td class="rowh">Actual: no disease</td><td class="ok">${cm[0][0]}</td><td class="no">${cm[0][1]}</td></tr>
      <tr><td class="rowh">Actual: disease</td><td class="no">${cm[1][0]}</td><td class="ok">${cm[1][1]}</td></tr></tbody></table></div>
      <h2>Classification report</h2><div class="scroll"><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Patients</th></tr></thead><tbody>${pcr}</tbody></table></div>
      <h2>Model comparison</h2><p class="muted">Five-fold cross-validated macro F1 on the training set.</p>${cmp}
      <h2>What the metrics mean</h2><p><b>Accuracy:</b> share classified correctly. <b>Precision:</b> when the model says a class, how often it is right. <b>Recall:</b> of the patients truly in a class, how many it finds. <b>F1:</b> low if either is low.</p>
      <div class="warn"><b>Limitations.</b> The dataset is synthetic and its inputs have almost no relationship with the outcome (every correlation is below 0.07). The model performs at chance level, the test set is small, and no clinical validation was done.</div>`;
    el.dataset.loaded = "1";
  } catch (e) { el.innerHTML = '<div class="warn">Could not load metrics. Check your connection and try again.</div>'; }
}

/* Install as an app (PWA) */
let deferred;
window.addEventListener("beforeinstallprompt", e => { e.preventDefault(); deferred = e; $("#installBtn").hidden = false; });
$("#installBtn").addEventListener("click", async () => { if (!deferred) return; deferred.prompt(); await deferred.userChoice; deferred = null; $("#installBtn").hidden = true; });
if ("serviceWorker" in navigator) window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js").catch(() => {}));

buildForm();
