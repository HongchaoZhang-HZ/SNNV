const root = document.getElementById("snnv-results");

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
const fmt = (x, d = 3) => (typeof x === "number" ? x.toFixed(d) : "—");
const prettyArch = (a) => (typeof a === "string" ? a.replace(/\$/g, "").replace(/\\times/g, "×") : "—");

function summaryTable(datasets, meta) {
  const t = el("table");
  t.innerHTML = `<caption style="text-align:left;opacity:.7">
    &epsilon;=${meta.epsilon}, k=${meta.k}, seed=${meta.seed} —
    source <code>${meta.source}</code></caption>
    <thead><tr><th>dataset</th><th>arch</th><th>n</th><th>certified %</th>
    <th>not robust</th><th>median gap</th><th>median time (s)</th><th>conclusion</th></tr></thead>`;
  const tb = el("tbody");
  for (const d of datasets) {
    const s = d.summary || {};
    const tr = el("tr");
    tr.innerHTML = `<td>${d.dataset}</td><td>${prettyArch(d.arch)}</td><td>${s.n ?? "—"}</td>
      <td>${fmt(s.certified_pct, 1)}</td><td>${s.not_robust_count ?? "—"}</td>
      <td>${fmt(s.median_gap, 1)}</td><td>${fmt(s.median_time_s, 4)}</td>
      <td>${s.conclusion ?? "—"}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  return t;
}

function baselineTable(baselines) {
  if (!baselines || !baselines.length) return el("p", null, "");
  const wrap = el("div");
  wrap.appendChild(el("h3", null, "SMT-baseline comparison"));
  const t = el("table");
  t.innerHTML = `<thead><tr><th>dataset</th><th>method</th><th>samples</th>
    <th>resolved</th><th>certified</th><th>timeout</th><th>median runtime (s)</th></tr></thead>`;
  const tb = el("tbody");
  for (const b of baselines) {
    const tr = el("tr");
    tr.innerHTML = `<td>${b.dataset_key ?? "—"}</td><td>${b.method ?? "—"}</td>
      <td>${b.samples ?? "—"}</td><td>${b.resolved ?? "—"}</td><td>${b.certified ?? "—"}</td>
      <td>${b.timeout ?? "—"}</td><td>${fmt(b.median_runtime_s, 3)}</td>`;
    tb.appendChild(tr);
  }
  t.appendChild(tb);
  wrap.appendChild(t);
  return wrap;
}

function caseCard(ds, row) {
  const robust = row.certified === true;
  const c = el("div", "rv-case " + (robust ? "robust" : "notrobust"));
  c.id = `${ds.dataset}.${row.sample_id}`;
  const ok = row.pred === row.label;
  c.innerHTML = `
    <div class="rv-kv"><span>#${row.sample_id} (img ${row.image_idx})</span>
      <span class="rv-badge ${robust ? "ok" : "bad"}">${robust ? "✓ certified" : "✗ not robust"}</span></div>
    <div class="rv-kv"><span>label ${row.label} / pred ${row.pred}</span><span>${ok ? "✓" : "✗"}</span></div>
    <div class="rv-kv"><span>latency cells</span><span>${row.n_cases ?? "—"}</span></div>
    <div class="rv-kv"><span>gap</span><span>${fmt(row.gap, 1)}</span></div>
    <div class="rv-kv"><span>runtime (s)</span><span>${fmt(row.runtime_s, 4)}</span></div>
    <div class="rv-kv"><span>pixels</span><span>${(row.pixels || []).join(", ")}</span></div>`;
  return c;
}

function renderCases(container, ds) {
  container.innerHTML = "";
  const grid = el("div", "rv-cases");
  for (const row of ds.rows) grid.appendChild(caseCard(ds, row));
  container.appendChild(grid);
}

async function main() {
  if (!root) return;
  let data;
  try {
    const resp = await fetch("_static/results_viz/data/results.json");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    data = await resp.json();
  } catch (err) {
    root.appendChild(el("p", null, "Failed to load results data: " + err.message));
    return;
  }
  root.appendChild(summaryTable(data.datasets, data.meta));
  root.appendChild(baselineTable(data.baselines));

  const tabs = el("div", "rv-tabs");
  const casePane = el("div");
  data.datasets.forEach((ds, i) => {
    const tab = el("div", "rv-tab" + (i === 0 ? " active" : ""), ds.dataset);
    tab.onclick = () => {
      [...tabs.children].forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      renderCases(casePane, ds);
    };
    tabs.appendChild(tab);
  });
  root.appendChild(tabs);
  root.appendChild(casePane);
  if (data.datasets[0]) renderCases(casePane, data.datasets[0]);

  const activateFromHash = () => {
    const hash = location.hash.slice(1);
    if (!hash) return;
    const dot = hash.lastIndexOf(".");
    const dsName = dot >= 0 ? hash.slice(0, dot) : hash;
    const idx = data.datasets.findIndex(d => d.dataset === dsName);
    if (idx >= 0) {
      [...tabs.children].forEach(t => t.classList.remove("active"));
      tabs.children[idx].classList.add("active");
      renderCases(casePane, data.datasets[idx]);
    }
    const target = document.getElementById(hash);
    if (target) target.scrollIntoView();
  };
  activateFromHash();
  window.addEventListener("hashchange", activateFromHash);
}
main();
