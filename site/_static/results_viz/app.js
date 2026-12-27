// Results browser.  Everything shown here is read from
// _static/results_viz/data/results.json; no value is computed beyond counts
// and ratios of fields that are already in that file.
const root = document.getElementById("snnv-results");

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
const fmt = (x, d = 3) => (typeof x === "number" ? x.toFixed(d) : "—");
const num = (x) => (x === null || x === undefined ? "—" : String(x));
const prettyArch = (a) =>
  (typeof a === "string" ? a.replace(/\$/g, "").replace(/\\times/g, "×") : "—");

// Verdict wording.  `certified` is a proof; anything else is an unproved
// case, which the archive never reports as a counterexample.
function verdict(row) {
  if (row.skipped === true) {
    return { key: "skip", label: "skipped", note: "the run recorded no verdict for this case." };
  }
  if (row.certified === true) {
    return { key: "ok", label: "certified", note: "a strictly positive margin was proved for every admissible perturbation (gap > 0)." };
  }
  if (row.gap === 0) {
    return { key: "tie", label: "tie not excluded", note: "the margin bound is exactly 0, so the predicted class is not provably strictly ahead; a tie is not excluded. This is not a witnessed prediction flip — no counterexample is recorded." };
  }
  if (typeof row.gap === "number" && row.gap < 0) {
    return { key: "open", label: "margin unproved", note: "the margin bound is negative, so a competitor is not excluded. The bound is a relaxation, so this is still not a witnessed prediction flip — no counterexample is recorded." };
  }
  return { key: "open", label: "unproved", note: "no positive margin was proved for this case." };
}

// ------------------------------------------------------------- overview --
function overview(datasets) {
  const wrap = el("section", "rv-block");
  wrap.appendChild(el("h3", null, "Certified cases per dataset"));
  const t = el("table", "rv-table rv-overview");
  t.innerHTML = `<thead><tr>
      <th scope="col">dataset</th>
      <th scope="col">architecture</th>
      <th scope="col">certified</th>
      <th scope="col" class="num">median gap</th>
      <th scope="col" class="num">median time (s)</th>
    </tr></thead>`;
  const tb = el("tbody");
  for (const d of datasets) {
    const s = d.summary || {};
    const n = typeof s.n === "number" ? s.n : (d.rows || []).length;
    const cert = typeof s.certified_count === "number" ? s.certified_count : null;
    const width = cert !== null && n ? (100 * cert) / n : 0;
    const share = typeof s.certified_pct === "number" ? ` (${fmt(s.certified_pct, 0)}%)` : "";
    const tr = el("tr");
    tr.innerHTML = `
      <th scope="row" data-label="dataset">${d.dataset}</th>
      <td data-label="architecture" class="mono">${prettyArch(d.arch)}</td>
      <td data-label="certified">
        <div class="rv-barcell">
          <div class="rv-bar" role="img"
               aria-label="${num(cert)} of ${num(n)} cases certified">
            <span style="width:${width.toFixed(1)}%"></span>
          </div>
          <span class="rv-barnum">${num(cert)} / ${num(n)}${share}</span>
        </div>
      </td>
      <td data-label="median gap" class="num">${fmt(s.median_gap, 1)}</td>
      <td data-label="median time (s)" class="num">${fmt(s.median_time_s, 3)}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  wrap.appendChild(t);
  return wrap;
}

// ---------------------------------------------------------------- cases --
function caseRows(ds) {
  const tb = el("tbody");
  const index = new Map();
  for (const row of ds.rows || []) {
    const v = verdict(row);
    const id = `${ds.dataset}.${row.sample_id}`;
    const tr = el("tr", `rv-row ${v.key}`);
    tr.id = id;
    tr.innerHTML = `
      <th scope="row" data-label="case">
        <button type="button" class="rv-expand" aria-expanded="false"
                aria-controls="${id}--detail">#${row.sample_id}</button></th>
      <td data-label="image" class="num">${num(row.image_idx)}</td>
      <td data-label="label → prediction" class="num">${num(row.label)} → ${num(row.pred)}</td>
      <td data-label="latency cells" class="num">${num(row.n_cases)}</td>
      <td data-label="gap" class="num">${fmt(row.gap, 1)}</td>
      <td data-label="time (s)" class="num">${fmt(row.runtime_s, 3)}</td>
      <td data-label="verdict"><span class="rv-chip ${v.key}">${v.label}</span></td>`;

    const det = el("tr", "rv-detail-row");
    det.hidden = true;
    const pixels = (row.pixels || []).join(", ");
    const choices = Array.isArray(row.choice_counts) ? row.choice_counts.join(", ") : "—";
    det.innerHTML = `<td colspan="7"><div class="rv-detail" id="${id}--detail">
        <dl>
          <div><dt>perturbed pixels</dt><dd class="mono">${pixels || "—"}</dd></div>
          <div><dt>feasible latencies per pixel</dt><dd class="mono">${choices}</dd></div>
          <div><dt>latency cells enumerated</dt><dd class="mono">${num(row.n_cases)}</dd></div>
          <div><dt>gap</dt><dd class="mono">${fmt(row.gap, 4)}</dd></div>
          <div><dt>verification time (s)</dt><dd class="mono">${fmt(row.runtime_s, 6)}</dd></div>
        </dl>
        <p class="rv-note"><b>${v.label}</b> — ${v.note}</p>
        <p class="rv-note">Pixel indices are zero-based into the flattened image.
          <a href="#${id}">Link to this case</a>.</p>
      </div></td>`;

    const btn = tr.querySelector(".rv-expand");
    btn.addEventListener("click", () => {
      const open = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", open ? "false" : "true");
      det.hidden = open;
    });
    tb.appendChild(tr);
    tb.appendChild(det);
    index.set(String(row.sample_id), { tr, det, btn });
  }
  return { tb, index };
}

function caseTable(ds) {
  const t = el("table", "rv-table rv-cases");
  t.innerHTML = `<caption>Select a case number to expand its timings and
      pixel indices.</caption>
    <thead><tr>
      <th scope="col">case</th>
      <th scope="col" class="num">image</th>
      <th scope="col" class="num">label → prediction</th>
      <th scope="col" class="num">latency cells</th>
      <th scope="col" class="num">gap</th>
      <th scope="col" class="num">time (s)</th>
      <th scope="col">verdict</th>
    </tr></thead>`;
  const { tb, index } = caseRows(ds);
  t.appendChild(tb);
  return { table: t, index };
}

// ------------------------------------------------------------ baselines --
function baselineTable(baselines) {
  if (!baselines || !baselines.length) return null;
  const wrap = el("section", "rv-block");
  wrap.appendChild(el("h3", null, "SMT baselines"));
  const t = el("table", "rv-table");
  t.innerHTML = `<caption>One MNIST query per method, each under its own time budget.
      The archive does not record their perturbation setting, so these rows are not a
      like-for-like comparison with the table above.</caption>
    <thead><tr>
      <th scope="col">method</th>
      <th scope="col" class="num">samples</th>
      <th scope="col" class="num">certified</th>
      <th scope="col" class="num">timeouts</th>
      <th scope="col" class="num">median runtime (s)</th>
      <th scope="col" class="num">budget (s)</th>
    </tr></thead>`;
  const tb = el("tbody");
  for (const b of baselines) {
    const tr = el("tr");
    tr.innerHTML = `
      <th scope="row" data-label="method" class="mono">${b.method ?? "—"}</th>
      <td data-label="samples" class="num">${num(b.samples)}</td>
      <td data-label="certified" class="num">${num(b.certified)}</td>
      <td data-label="timeouts" class="num">${num(b.timeout)}</td>
      <td data-label="median runtime (s)" class="num">${fmt(b.median_runtime_s, 2)}</td>
      <td data-label="budget (s)" class="num">${num(b.timeout_s)}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  wrap.appendChild(t);
  return wrap;
}

function legend() {
  const p = el("section", "rv-block rv-legend");
  p.innerHTML = `
    <p><b>certified</b> — <code>gap &gt; 0</code> was proved: no admissible
       perturbation can even tie the predicted class.</p>
    <p><b>tie not excluded</b> — <code>gap = 0</code>, so the predicted class is not
       provably <i>strictly</i> ahead. No counterexample is recorded.</p>
    <p><b>margin unproved</b> — <code>gap &lt; 0</code>. The bound is a relaxation,
       so this is still not a witnessed flip.</p>
    <p><code>gap</code> is a sound lower bound on
       min<sub>c ≠ prediction</sub>(y<sub>prediction</sub> − y<sub>c</sub>);
       <i>latency cells</i> counts the latency combinations enumerated for the case.</p>`;
  return p;
}

// ----------------------------------------------------------------- main --
async function main() {
  if (!root) return;
  let data;
  try {
    const resp = await fetch("_static/results_viz/data/results.json");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    data = await resp.json();
  } catch (err) {
    root.appendChild(el("p", "rv-note", "Failed to load results data: " + err.message));
    return;
  }
  const datasets = data.datasets || [];
  const meta = data.meta || {};

  root.appendChild(el("p", "rv-meta",
    `ε = ${num(meta.epsilon)} · k = ${num(meta.k)} perturbed pixels · `
    + `seed ${num(meta.seed)} · source <code>${meta.source ?? "—"}</code>`));
  root.appendChild(overview(datasets));

  const picker = el("section", "rv-block");
  picker.appendChild(el("h3", null, "Cases"));
  const controls = el("div", "rv-controls");
  controls.innerHTML = `
    <label for="rv-dataset">Dataset</label>
    <select id="rv-dataset">${datasets
      .map((d, i) => `<option value="${i}">${d.dataset}</option>`).join("")}</select>
    <label class="rv-check"><input type="checkbox" id="rv-uncert"> uncertified only</label>
    <span class="rv-count" id="rv-count"></span>`;
  picker.appendChild(controls);
  const casePane = el("div");
  picker.appendChild(casePane);
  root.appendChild(picker);

  const baselines = baselineTable(data.baselines);
  if (baselines) root.appendChild(baselines);
  root.appendChild(legend());

  const select = controls.querySelector("#rv-dataset");
  const onlyOpen = controls.querySelector("#rv-uncert");
  const counter = controls.querySelector("#rv-count");
  let current = { index: new Map(), ds: null };

  const applyFilter = () => {
    let shown = 0;
    for (const row of (current.ds?.rows || [])) {
      const entry = current.index.get(String(row.sample_id));
      if (!entry) continue;
      const hide = onlyOpen.checked && row.certified === true;
      entry.tr.hidden = hide;
      if (hide) {
        entry.det.hidden = true;
        entry.btn.setAttribute("aria-expanded", "false");
      } else {
        shown += 1;
      }
    }
    counter.textContent = `${shown} of ${(current.ds?.rows || []).length} cases shown`;
  };

  const show = (i) => {
    const ds = datasets[i];
    if (!ds) return;
    casePane.innerHTML = "";
    const { table, index } = caseTable(ds);
    casePane.appendChild(table);
    current = { index, ds };
    select.value = String(i);
    applyFilter();
  };

  select.addEventListener("change", () => {
    const i = Number(select.value);
    show(i);
    if (datasets[i]) history.replaceState(null, "", "#" + encodeURIComponent(datasets[i].dataset));
  });
  onlyOpen.addEventListener("change", applyFilter);

  const openFromHash = () => {
    const raw = location.hash.slice(1);
    let hash = raw;
    try { hash = decodeURIComponent(raw); } catch { hash = raw; }
    if (!hash) return false;
    const dot = hash.lastIndexOf(".");
    const dsName = dot >= 0 ? hash.slice(0, dot) : hash;
    const i = datasets.findIndex((d) => d.dataset === dsName);
    if (i < 0) return false;
    show(i);
    if (dot >= 0) {
      const entry = current.index.get(hash.slice(dot + 1));
      if (entry) {
        onlyOpen.checked = false;
        applyFilter();
        entry.btn.setAttribute("aria-expanded", "true");
        entry.det.hidden = false;
        entry.tr.classList.add("rv-target");
        entry.tr.scrollIntoView({ block: "center" });
      }
    }
    return true;
  };

  if (!openFromHash()) show(0);
  window.addEventListener("hashchange", () => {
    for (const { tr } of current.index.values()) tr.classList.remove("rv-target");
    openFromHash();
  });
}
main();
