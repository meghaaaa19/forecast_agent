/* ═══════════════════════════════════════════════════════
   FORECAST AGENT — FRONTEND APPLICATION
════════════════════════════════════════════════════════ */

// ──────────────────────── STATE ────────────────────────
const S = {
  uploadId: null,
  filename: null,
  sheets: [],
  sheetName: null,
  columns: [],
  numericColumns: [],
  selectedColumn: null,
  missingStrategy: "interpolate",
  includeCi: true,
  frequency: "MS",
  basicDiag: null,
  fullDiag: null,
  interpretedQuery: null,
  forecastResult: null,
  exportPath: null,
  currentStep: "upload",
  forcedModel: null,
  lastForecastBody: null,
  lastForecastEndpoint: null,
  lastForecastIntent: null,
};

// ──────────────────────── DOM HELPERS ──────────────────
const $  = id  => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

function show(id){ $(id).classList.remove("hidden"); }
function hide(id){ $(id).classList.add("hidden"); }
function toggle(id, v){ v ? show(id) : hide(id); }

function setStatus(txt, cls = "") {
  const p = $("status-pill");
  p.textContent = txt;
  p.className = "status-pill" + (cls ? " " + cls : "");
}

function toast(msg, type = "") {
  const t = $("toast");
  t.textContent = msg;
  t.className   = "toast" + (type ? " " + type : "");
  show("toast");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => hide("toast"), 4500);
}

function buildTable(rows, headers) {
  if (!rows || rows.length === 0) return '<p class="no-data-msg">No data to display.</p>';
  const thead = headers || Object.keys(rows[0]);
  // Detect which columns are numeric by inspecting first non-null value
  const numericCols = new Set();
  thead.forEach(h => {
    const sample = rows.find(r => r[h] !== null && r[h] !== undefined && r[h] !== "");
    if (sample && (typeof sample[h] === "number" || (typeof sample[h] === "string" && !isNaN(Number(sample[h])) && sample[h] !== ""))) {
      numericCols.add(h);
    }
  });
  const html  = [
    '<table>',
    '<thead><tr>' + thead.map(h => `<th class="${numericCols.has(h) ? "numeric" : ""}">${h}</th>`).join("") + '</tr></thead>',
    '<tbody>',
    ...rows.slice(0, 200).map(row =>
      '<tr>' + thead.map(h => {
        const v = row[h];
        if (v === null || v === undefined || v === "") return '<td class="null">—</td>';
        const numeric = typeof v === "number" || (typeof v === "string" && !isNaN(Number(v)) && v !== "");
        return `<td class="${numeric ? "numeric" : ""}">${typeof v === "number" ? fmtNum(v) : v}</td>`;
      }).join("") + '</tr>'
    ),
    '</tbody></table>',
  ];
  return html.join("");
}

function fmtNum(n) {
  if (n === null || n === undefined) return "—";
  if (Math.abs(n) === 0) return "0";
  if (Math.abs(n) < 0.01) return n.toExponential(2);
  return n.toLocaleString("en-US", { maximumFractionDigits: 3 });
}

function metricCard(label, value, sub="", cls="accent") {
  return `<div class="metric-card ${cls}">
    <div class="metric-label">${label}</div>
    <div class="metric-value">${value}</div>
    ${sub ? `<div class="metric-sub">${sub}</div>` : ""}
  </div>`;
}

// ──────────────────────── STEP NAVIGATION ──────────────
const STEPS = ["upload", "diagnostics", "query", "results"];

function goStep(step) {
  STEPS.forEach(s => {
    const sec = $(`step-${s}`);
    const btn = $(`nav-${s}`);
    if (!sec || !btn) return;
    sec.classList.remove("active");
    btn.classList.remove("active");
  });
  $(`step-${step}`).classList.add("active");
  $(`nav-${step}`).classList.add("active");
  S.currentStep = step;
  window.scrollTo({ top: 0, behavior: "smooth" });
  $("mainContent").scrollTo({ top: 0, behavior: "smooth" });
}

function unlockStep(step) {
  const btn = $(`nav-${step}`);
  if (!btn) return;
  btn.classList.remove("locked");
  btn.addEventListener("click", () => !btn.classList.contains("locked") && goStep(step), { once: false });
}

// Keep connectors in sync
function activateConnector(n) {
  const c = $(`conn-${n}`);
  if (c) c.classList.add("active");
}

function markDone(step) {
  const btn = $(`nav-${step}`);
  if (btn) btn.classList.add("done");
}

// Nav click bindings
$$(".step-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    if (btn.classList.contains("locked")) return;
    goStep(btn.dataset.step);
  });
});

// Mobile sidebar toggle
const mobileMenuBtn = $("mobileMenuBtn");
if (mobileMenuBtn) {
  mobileMenuBtn.addEventListener("click", () => {
    $("sidebar").classList.toggle("mobile-open");
  });
}

// ══════════════════════════════════════════════════════
// STEP 1 — UPLOAD
// ══════════════════════════════════════════════════════

const uploadZone  = $("uploadZone");
const fileInput   = $("fileInput");
const browseBtn   = $("browseBtn");
const loadPreviewBtn = $("loadPreviewBtn");

browseBtn.addEventListener("click", () => fileInput.click());

uploadZone.addEventListener("click", e => {
  if (e.target !== browseBtn) fileInput.click();
});

uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
uploadZone.addEventListener("dragleave",  () => uploadZone.classList.remove("drag-over"));
uploadZone.addEventListener("drop",       e => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length) handleFileSelected(e.dataTransfer.files[0]);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) handleFileSelected(fileInput.files[0]);
});

async function handleFileSelected(file) {
  $("uploadFileName").textContent = file.name;
  setStatus("Uploading…");
  hide("previewSection");

  const fd = new FormData();
  fd.append("file", file);

  try {
    const res  = await fetch("/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    S.uploadId  = data.upload_id;
    S.filename  = file.name;
    S.sheets    = data.sheets || [];

    if (S.sheets.length > 1) {
      const sel = $("sheetSelect");
      sel.innerHTML = S.sheets.map(s => `<option value="${s}">${s}</option>`).join("");
      sel.value = S.sheets[0];
      S.sheetName = S.sheets[0];    // always initialise to first sheet
      show("sheetSelectorRow");
    } else {
      hide("sheetSelectorRow");
      S.sheetName = S.sheets[0] || null;
    }

    loadPreviewBtn.disabled = false;
    setStatus("File uploaded");
    toast("File uploaded successfully", "success");
  } catch (err) {
    setStatus("Error");
    toast(err.message, "error");
  }
}

$("sheetSelect").addEventListener("change", e => {
  S.sheetName = e.target.value;
  if (S.uploadId) loadPreview();   // auto-reload preview when sheet changes
});

loadPreviewBtn.addEventListener("click", loadPreview);

async function loadPreview() {
  loadPreviewBtn.disabled = true;
  loadPreviewBtn.textContent = "Loading…";
  hide("previewSection");

  const sheet = $("sheetSelect").value || S.sheetName || "";
  const qs    = new URLSearchParams({ upload_id: S.uploadId, ...(sheet ? { sheet_name: sheet } : {}) });

  try {
    const res  = await fetch(`/preview?${qs}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Preview failed");

    S.columns       = data.columns;
    S.numericColumns = data.numeric_columns;
    S.sheetName     = sheet || null;

    // Meta row
    $("previewMeta").innerHTML = [
      `<span class="meta-item"><strong>${data.total_rows.toLocaleString()}</strong> rows</span>`,
      `<span class="meta-item"><strong>${data.columns.length}</strong> columns</span>`,
      data.date_range.start ? `<span class="meta-item">Date: <strong>${data.date_range.start}</strong> → <strong>${data.date_range.end}</strong></span>` : "",
    ].filter(Boolean).join("");

    // Column chips
    $("columnChips").innerHTML = data.columns.map(c => {
      const cls = c === "Period" ? "chip date" : (data.numeric_columns.includes(c) ? "chip numeric" : "chip");
      return `<span class="${cls}">${c}</span>`;
    }).join("");

    // Preview table
    $("previewTableWrap").innerHTML = buildTable(data.preview, data.columns);

    show("previewSection");
    activateConnector(1);
    setStatus("Ready");
    loadPreviewBtn.textContent = "Load Preview →";
    loadPreviewBtn.disabled = false;
  } catch (err) {
    loadPreviewBtn.textContent = "Load Preview →";
    loadPreviewBtn.disabled = false;
    setStatus("Error");
    toast(err.message, "error");
  }
}

$("goDiagnosticsBtn").addEventListener("click", () => {
  markDone("upload");
  unlockStep("diagnostics");
  goStep("diagnostics");
  runBasicDiagnostics();
});

// ══════════════════════════════════════════════════════
// STEP 2 — DIAGNOSTICS
// ══════════════════════════════════════════════════════

async function runBasicDiagnostics() {
  $("basicDiagContent").innerHTML = '<div class="spinner-wrap"><div class="spinner"></div><p>Analysing dataset…</p></div>';
  hide("missingCard");
  hide("colSelectCard");
  hide("fullDiagResults");

  const qs = new URLSearchParams({
    upload_id: S.uploadId,
    ...(S.sheetName ? { sheet_name: S.sheetName } : {}),
  });

  try {
    const res  = await fetch(`/diagnostics/basic?${qs}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Diagnostics failed");

    S.basicDiag = data;
    S.frequency  = data.frequency || "MS";

    $("basicDiagContent").innerHTML = `
      <div class="metrics-grid">
        ${metricCard("Frequency", data.frequency, data.frequency_label, "accent")}
        ${metricCard("Total Rows", data.total_rows.toLocaleString(), "", "blue")}
        ${metricCard("Date Start", data.date_range.start || "—", "", "blue")}
        ${metricCard("Date End",   data.date_range.end   || "—", "", "blue")}
        ${metricCard("Missing Cols", Object.keys(data.missing).length, data.has_missing ? "Has gaps" : "Clean", data.has_missing ? "warn" : "accent")}
      </div>
    `;

    // Missing values section
    show("missingCard");
    renderMissingCard(data);

    // Column selector for full diagnostics
    show("colSelectCard");
    populateDiagColSelect();
    setStatus("Basic diagnostics done");
  } catch (err) {
    $("basicDiagContent").innerHTML = `<p style="color:var(--danger);padding:16px">${err.message}</p>`;
    setStatus("Error");
    toast(err.message, "error");
  }
}

function renderMissingCard(data) {
  if (!data.has_missing) {
    $("missingContent").innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;color:var(--accent);padding:8px 0">
        <span>✓</span><span>No missing values detected. Your dataset is clean.</span>
      </div>`;
    return;
  }

  const rows = Object.entries(data.missing).map(([col, info]) => `
    <div class="missing-row">
      <div>
        <div style="font-weight:600;color:var(--text)">${col}</div>
        <div class="missing-bar-wrap"><div class="missing-bar" style="width:${Math.min(Number(info.pct), 100)}%"></div></div>
      </div>
      <span>${info.count} missing</span>
      <span class="badge badge-warn">${Number(info.pct).toFixed(1)}%</span>
    </div>`).join("");

  const sug = data.ai_suggestion;
  $("missingContent").innerHTML = `
    <div class="missing-col-list">${rows}</div>
    <div class="ai-suggestion-box">
      <div class="ai-tag">AI Recommendation</div>
      <div class="ai-strategy">${strategyLabel(sug.strategy)}</div>
      <div>${sug.reasoning}</div>
    </div>
    <p style="font-size:.82rem;color:var(--text-dim);margin-top:8px">
      You can choose a different strategy in the column analysis below.
    </p>`;

  // Pre-select AI suggestion in strategy dropdown
  $("diagStrategySelect").value = sug.strategy;
  S.missingStrategy = sug.strategy;
}

function strategyLabel(s) {
  return { interpolate:"Linear interpolation", ffill:"Forward fill", bfill:"Back fill",
           mean:"Column mean", median:"Column median", drop:"Drop rows", ignore:"No strategy (keep gaps)" }[s] || s;
}

function populateDiagColSelect() {
  const sel = $("diagColSelect");
  sel.innerHTML = S.numericColumns.map(c => `<option value="${c}">${c}</option>`).join("");
  if (S.numericColumns.length > 0) {
    S.selectedColumn = S.numericColumns[0];
    sel.value = S.selectedColumn;
  }
}

$("diagColSelect").addEventListener("change",     e => { S.selectedColumn = e.target.value; });
$("diagStrategySelect").addEventListener("change", e => { S.missingStrategy = e.target.value; });

$("applyMissingBtn").addEventListener("click", applyMissingStrategy);

async function applyMissingStrategy() {
  const strat    = $("diagStrategySelect").value;
  const applyAll = $("applyAllColsCb").checked;
  const col      = applyAll ? null : ($("diagColSelect").value || null);

  S.missingStrategy = strat;

  const btn = $("applyMissingBtn");
  btn.disabled = true;
  btn.textContent = "Applying…";
  $("missingApplyResult").innerHTML = '<div class="spinner-wrap"><div class="spinner"></div><p>Applying strategy…</p></div>';
  show("missingApplyResult");

  try {
    const res  = await fetch("/missing/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_id:  S.uploadId,
        sheet_name: S.sheetName || undefined,
        columns:    col ? [col] : null,
        strategy:   strat,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Apply failed");

    // Summary
    const filledLines = Object.entries(data.filled_counts || {})
      .filter(([, n]) => n > 0)
      .map(([c, n]) => `<li><strong>${c}</strong>: ${n} value(s) filled</li>`)
      .join("");
    const allGood = !filledLines;

    $("missingApplyResult").innerHTML = `
      <div class="apply-result-header">
        <span class="badge ${allGood ? "badge-ok" : "badge-accent"}">
          ${allGood ? "✓ No gaps in selected column(s)" : "✓ Strategy applied"}
        </span>
        <span style="font-size:.82rem;color:var(--text-dim)">${strategyLabel(strat)} — ${applyAll ? "all columns" : col}</span>
      </div>
      ${filledLines ? `<ul class="filled-list">${filledLines}</ul>` : ""}
      <div class="missing-preview-label">Preview (first 30 rows, affected column(s)):</div>
      <div class="table-wrap">${buildTable(data.preview, data.preview_columns)}</div>`;

    toast("Strategy applied successfully", "success");
  } catch (err) {
    $("missingApplyResult").innerHTML = `<p style="color:var(--danger);padding:12px">${err.message}</p>`;
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Apply & Preview →";
  }
}

$("runFullDiagBtn").addEventListener("click", runFullDiagnostics);

async function runFullDiagnostics() {
  const col = $("diagColSelect").value;
  const strat = $("diagStrategySelect").value;
  S.selectedColumn  = col;
  S.missingStrategy = strat;

  hide("fullDiagResults");
  $("diagMetrics").innerHTML = "";
  $("outlierContent").innerHTML = '<div class="spinner-wrap"><div class="spinner"></div><p>Detecting outliers…</p></div>';
  $("decompositionContent").innerHTML = '<div class="spinner-wrap"><div class="spinner"></div><p>Decomposing series…</p></div>';
  show("fullDiagResults");
  setStatus("Running diagnostics…");

  try {
    const res  = await fetch("/diagnostics/full", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_id:        S.uploadId,
        sheet_name:       S.sheetName  || undefined,
        column:           col,
        missing_strategy: strat,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Full diagnostics failed");

    S.fullDiag = data;

    // Metrics
    const tDir    = data.trend_direction;
    const tColor  = tDir === "upward" ? "accent" : tDir === "downward" ? "danger" : "blue";
    const tPct    = (Math.abs(data.trend_strength) * 100).toFixed(0);
    const sPct    = (data.seasonality_strength * 100).toFixed(0);

    $("diagMetrics").innerHTML = [
      metricCard("Column",    col,                                        data.frequency, "blue"),
      metricCard("Trend",     tDir.charAt(0).toUpperCase()+tDir.slice(1), `${tPct}% strength`, tColor),
      metricCard("Seasonality", `${sPct}%`,                              sPct > 30 ? "Present" : "Weak", sPct > 30 ? "accent" : "blue"),
      metricCard("Outliers",  data.outlier_count,                        data.outlier_count > 0 ? "Found" : "Clean", data.outlier_count > 0 ? "danger" : "accent"),
    ].join("");

    // Outlier section
    if (data.plot_paths.outlier) {
      $("outlierContent").innerHTML = `
        <img class="diag-img" src="/plots/${data.plot_paths.outlier.replace('plots/', '')}" alt="Outlier chart" onerror="this.src='/download/${data.plot_paths.outlier}'" />
        ${renderOutlierTable(data.outlier_details)}`;
    } else {
      $("outlierContent").innerHTML = '<p class="no-data-msg">Insufficient data for outlier analysis (minimum 24 points required).</p>';
    }

    // Decomposition section
    if (data.plot_paths.decomposition) {
      $("decompositionContent").innerHTML = `
        <img class="diag-img" src="/plots/${data.plot_paths.decomposition.replace('plots/', '')}" alt="Decomposition chart" onerror="this.src='/download/${data.plot_paths.decomposition}'" />`;
    } else {
      $("decompositionContent").innerHTML = '<p class="no-data-msg">Insufficient data for seasonal decomposition (minimum 24 points required).</p>';
    }

    show("fullDiagResults");
    setStatus("Diagnostics complete");
    activateConnector(2);
  } catch (err) {
    $("outlierContent").innerHTML = `<p style="color:var(--danger);padding:16px">${err.message}</p>`;
    $("decompositionContent").innerHTML = "";
    setStatus("Error");
    toast(err.message, "error");
  }
}

function renderOutlierTable(details) {
  if (!details || details.length === 0) return '<p style="color:var(--accent);margin-top:12px;font-size:.85rem">✓ No outliers detected</p>';
  const html = `<div class="outlier-table-wrap"><div class="table-wrap">${buildTable(details, ["date","actual_value","expected_value","z_score"])}</div></div>`;
  return html;
}

$("goQueryBtn").addEventListener("click", () => {
  markDone("diagnostics");
  unlockStep("query");
  goStep("query");
});

// ══════════════════════════════════════════════════════
// STEP 3 — FORECAST QUERY
// ══════════════════════════════════════════════════════

$("interpretQueryBtn").addEventListener("click", interpretQuery);

async function interpretQuery() {
  const q = $("queryInput").value.trim();
  if (!q) { toast("Please enter a query first.", "error"); return; }

  hide("interpretCard");
  setStatus("Interpreting…");
  $("interpretQueryBtn").disabled = true;
  $("interpretQueryBtn").textContent = "Interpreting…";

  try {
    const res  = await fetch("/query/interpret", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_query: q,
        upload_id:  S.uploadId,
        sheet_name: S.sheetName || undefined,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Interpretation failed");

    S.interpretedQuery = data;

    // Mode label
    const modeLabel = { single: "Single Column", multi: "Multiple Columns", all: "All Columns" }[data.mode] || data.mode;
    const colLabel  = data.mode === "single"
      ? (data.target_column || "—")
      : data.mode === "multi"
        ? data.target_columns.join(", ")
        : `All (${data.available_columns.length}) columns`;

    // Build column checkboxes for override
    const allCols = data.available_columns || [];
    const defaultSelected = new Set(
      data.mode === "single" ? (data.target_column ? [data.target_column] : []) :
      data.mode === "multi"  ? (data.target_columns || []) :
      allCols
    );
    const colCheckboxes = allCols.map(c => `
      <label class="col-checkbox-label">
        <input type="checkbox" class="col-override-cb" value="${c}" ${defaultSelected.has(c) ? "checked" : ""} />
        <span>${c}</span>
      </label>`).join("");

    $("interpretContent").innerHTML = `
      <div class="summary-box">${data.interpretation_summary}</div>
      <div class="interpret-grid">
        <div class="interpret-item"><div class="it-label">Mode</div><div class="it-value">${modeLabel}</div></div>
        <div class="interpret-item"><div class="it-label">Column(s)</div><div class="it-value">${colLabel}</div></div>
        <div class="interpret-item"><div class="it-label">Horizon</div><div class="it-value">${data.horizon_label}</div></div>
        ${data.column_last_date ? `<div class="interpret-item"><div class="it-label">Last Date</div><div class="it-value">${data.column_last_date}</div></div>` : ""}
      </div>
      <div class="override-section hidden" id="colOverrideSection">
        <div class="override-section-label">Select column(s) to forecast:</div>
        <div class="col-checkbox-select-row">
          <button class="btn btn-xs" id="selectAllColsBtn">Select All</button>
          <button class="btn btn-xs" id="deselectAllColsBtn">Deselect All</button>
        </div>
        <div class="col-checkbox-grid">${colCheckboxes}</div>
      </div>
      <div class="override-section hidden" id="horizonOverrideSection">
        <div class="override-section-label">Override horizon:</div>
        <div class="horizon-type-toggle">
          <label><input type="radio" name="horizonType" value="steps" checked /> Number of steps</label>
          <label><input type="radio" name="horizonType" value="date" /> Until a specific date</label>
        </div>
        <div id="horizonStepsWrap">
          <input type="number" id="overrideHorizon" class="input" min="1" max="120" placeholder="e.g. 12" />
        </div>
        <div id="horizonDateWrap" class="hidden">
          <input type="date" id="overrideHorizonDate" class="input" />
        </div>
      </div>`;

    // Wire up horizon type toggle
    document.querySelectorAll("input[name='horizonType']").forEach(radio => {
      radio.addEventListener("change", () => {
        const isDate = radio.value === "date" && radio.checked;
        toggle("horizonDateWrap", isDate);
        toggle("horizonStepsWrap", !isDate);
      });
    });

    // Wire up select/deselect all
    document.getElementById("selectAllColsBtn")?.addEventListener("click", () => {
      document.querySelectorAll(".col-override-cb").forEach(cb => cb.checked = true);
    });
    document.getElementById("deselectAllColsBtn")?.addEventListener("click", () => {
      document.querySelectorAll(".col-override-cb").forEach(cb => cb.checked = false);
    });

    show("interpretCard");
    activateConnector(3);
    setStatus("Query interpreted");
  } catch (err) {
    setStatus("Error");
    toast(err.message, "error");
  } finally {
    $("interpretQueryBtn").disabled = false;
    $("interpretQueryBtn").textContent = "Interpret Query →";
  }
}

$("editQueryBtn").addEventListener("click", () => {
  hide("interpretCard");
  $("queryInput").focus();
});

// Sync CI toggle to state whenever the interpret card is visible
document.addEventListener("change", e => {
  if (e.target && e.target.id === "includeCiCb") {
    S.includeCi = e.target.checked;
  }
});

$("toggleOverrideBtn").addEventListener("click", () => {
  const sec = $("horizonOverrideSection");
  if (sec) {
    sec.classList.toggle("hidden");
    const inp = $("overrideHorizon");
    if (inp && !sec.classList.contains("hidden")) inp.focus();
  }
});

$("toggleColOverrideBtn").addEventListener("click", () => {
  const sec = $("colOverrideSection");
  if (sec) sec.classList.toggle("hidden");
});

$("confirmForecastBtn").addEventListener("click", confirmAndRunForecast);

async function confirmAndRunForecast() {
  const intent = S.interpretedQuery;
  if (!intent) { toast("Please interpret a query first.", "error"); return; }

  // ── Column override ──────────────────────────────────
  const checkedCbs = [...document.querySelectorAll(".col-override-cb:checked")];
  const overrideCols = checkedCbs.map(cb => cb.value);

  // ── Horizon override ─────────────────────────────────
  const horizonType = document.querySelector("input[name='horizonType']:checked")?.value || "steps";
  let horizon;
  if (horizonType === "date") {
    const dateVal = $("overrideHorizonDate")?.value;
    if (dateVal) {
      // Convert date to steps using last_date + frequency
      const lastDate = new Date(intent.last_date);
      const targetDate = new Date(dateVal);
      const freq = S.frequency || "MS";
      if (freq === "D") {
        horizon = Math.max(1, Math.round((targetDate - lastDate) / 86400000));
      } else if (freq === "W") {
        horizon = Math.max(1, Math.round((targetDate - lastDate) / (7 * 86400000)));
      } else if (freq === "Q") {
        const diffMonths = (targetDate.getFullYear() - lastDate.getFullYear()) * 12 +
                           (targetDate.getMonth() - lastDate.getMonth());
        horizon = Math.max(1, Math.round(diffMonths / 3));
      } else if (freq === "A" || freq === "Y") {
        horizon = Math.max(1, targetDate.getFullYear() - lastDate.getFullYear());
      } else {
        // Default: monthly
        horizon = Math.max(1, (targetDate.getFullYear() - lastDate.getFullYear()) * 12 +
                               (targetDate.getMonth() - lastDate.getMonth()));
      }
    } else {
      horizon = intent.horizon_steps;
    }
  } else {
    const overrideVal = $("overrideHorizon")?.value;
    horizon = overrideVal ? parseInt(overrideVal, 10) : intent.horizon_steps;
  }

  markDone("query");
  unlockStep("results");
  goStep("results");
  show("resultsLoading");
  hide("resultsTabs");
  setStatus("Forecasting…");

  // Build a user_query string that encodes the horizon so the backend parses it
  const horizonQuery = `${intent.raw_query} for the next ${horizon} periods`;

  // Pick the right endpoint & body — honour column overrides
  let endpoint, body;
  let effectiveMode = intent.mode;

  // Determine effective mode from column override
  if (overrideCols.length > 0) {
    if (overrideCols.length === 1) {
      effectiveMode = "single";
    } else if (overrideCols.length < (intent.available_columns || []).length) {
      effectiveMode = "multi";
    } else {
      effectiveMode = "all";
    }
  }

  const base = {
    upload_id:           S.uploadId,
    sheet_name:          S.sheetName || undefined,
    user_query:          horizonQuery,
    missing_strategy:    S.missingStrategy,
    include_ci:          S.includeCi,
    include_plots:       true,
    include_explanation: true,
    evaluation_horizon:  12,
  };

  if (effectiveMode === "single") {
    endpoint = "/forecast/single";
    const col = overrideCols.length === 1 ? overrideCols[0] : (intent.target_column || S.selectedColumn);
    body = { ...base, target_column: col };
  } else if (effectiveMode === "multi") {
    endpoint = "/forecast/multi";
    const cols = overrideCols.length > 0 ? overrideCols : intent.target_columns;
    body = { ...base, target_columns: cols };
  } else {
    endpoint = "/forecast/all";
    body = base;
  }

  try {
    const res  = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Forecast failed");

    S.forecastResult = data;
    S.exportPath     = data.export_path || data.output_path || null;
    S.lastForecastEndpoint = endpoint;
    S.lastForecastBody = body;
    S.lastForecastIntent = { ...intent, mode: effectiveMode };

    const effectiveIntent = S.lastForecastIntent;
    hide("resultsLoading");
    await populateResults(data, effectiveIntent);
    show("resultsTabs");
    setStatus("Done");
    toast("Forecast complete!", "success");
    $("resultsSubtitle").textContent = intent.interpretation_summary;
  } catch (err) {
    hide("resultsLoading");
    setStatus("Error");
    toast(err.message, "error");
    $("resultsLoading").innerHTML = `<p style="color:var(--danger);padding:24px">${err.message}</p>`;
    show("resultsLoading");
  }
}

// ══════════════════════════════════════════════════════
// STEP 4 — RESULTS
// ══════════════════════════════════════════════════════

// Tab switching
$$(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach(b => b.classList.remove("active"));
    $$(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    const panel = $(`tab-${btn.dataset.tab}`);
    if (panel) panel.classList.add("active");
  });
});

async function populateResults(data, intent) {
  const isSingle = (intent.mode === "single");
  const gallery  = $("plotGallery");
  gallery.className = "plot-gallery";
  gallery.innerHTML = "";

  if (isSingle) {
    // data.plot_paths = { backtest: "...", forecast: "..." }
    addPlotCard(gallery, "Forecast", data.plot_paths?.forecast);
    addPlotCard(gallery, "Backtest", data.plot_paths?.backtest);
  } else {
    // data.results = [{ column, plot_paths: { forecast, backtest }, ... }]
    (data.results || []).forEach(r => {
      addPlotCard(gallery, `${r.column} — Forecast`, r.plot_paths?.forecast);
      addPlotCard(gallery, `${r.column} — Backtest`, r.plot_paths?.backtest);
    });
  }

  // --- Explanation tab ---
  buildExplanationCard(data, intent, isSingle);

  // --- Re-run card ---
  populateRerunCard(data, isSingle);

  // --- Download button ---
  const exportPath = S.exportPath;
  if (exportPath) {
    $("downloadForecastBtn").onclick = () => {
      window.location.href = `/download/${exportPath}`;
    };
    try {
      await loadExcelTabs(exportPath, data, isSingle);
    } catch (e) {
      $("forecastTableWrap").innerHTML = `<p class="no-data-msg">Could not parse export file: ${e.message}</p>`;
      renderTablesFromJson(data, isSingle);
    }
  } else {
    renderTablesFromJson(data, isSingle);
  }
}

function addPlotCard(container, title, path) {
  if (!path) return;
  const card = document.createElement("div");
  card.className = "plot-card";
  const cleanPath = path.replace(/^\.\//, "");
  card.innerHTML = `<h3>${title}</h3><img src="/${cleanPath}" alt="${title}" onerror="this.src='/download/${cleanPath}'" />`;
  container.appendChild(card);
}

async function loadExcelTabs(exportPath, data, isSingle) {
  const cleanPath = exportPath.replace(/^\.\//, "");
  const resp = await fetch(`/download/${cleanPath}`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const buf = await resp.arrayBuffer();
  const wb  = XLSX.read(buf, { type: "array" });

  // Parse all sheets
  const sheetMap = {};
  wb.SheetNames.forEach(name => {
    const ws   = wb.Sheets[name];
    const rows = XLSX.utils.sheet_to_json(ws, { header: 1 });
    if (rows.length < 2) return;
    const headers = rows[0].map(String);
    const body    = rows.slice(1).map(r => {
      const obj = {};
      headers.forEach((h, i) => { obj[h] = r[i] ?? null; });
      return obj;
    });
    sheetMap[name.toLowerCase()] = { headers, body, name };
  });

  // The export sheet is named "<col>_Fcst" — grab the first sheet we find
  const allSheets = Object.values(sheetMap);
  const mainSheet = findSheet(sheetMap, ["fcst", "forecast", "sheet"])
                    || allSheets[0];

  // ── Dedicated Forecast sheet (future-only rows, written by backend) ─────
  const dedicatedFcSheet = findSheet(sheetMap, ["^forecast$"]);
  // ── Dedicated Backtest sheet (test-window rows, written by backend) ──────
  const dedicatedBtSheet = findSheet(sheetMap, ["^backtest$"]);

  // ── Forecast tab ─────────────────────────────────────────────────────────
  if (dedicatedFcSheet) {
    // Backend wrote a clean Forecast sheet — use it directly
    $("forecastTableWrap").innerHTML = buildTable(dedicatedFcSheet.body, dedicatedFcSheet.headers);
  } else if (mainSheet) {
    const { headers, body } = mainSheet;
    // Rows where Actual is present → historical / backtest rows
    // Rows where Actual is null/empty → pure forecast rows
    const forecastRows = body.filter(r => r["Actual"] == null || r["Actual"] === "");
    // Forecast table: remove Actual + Lower_CI/Upper_CI columns shown cleanly
    const forecastHeaders = headers.filter(h => h !== "Actual");
    $("forecastTableWrap").innerHTML = forecastRows.length
      ? buildTable(forecastRows, forecastHeaders)
      : buildTable(body.map(r => { const o = {...r}; delete o["Actual"]; return o; }), forecastHeaders);
  } else {
    $("forecastTableWrap").innerHTML = '<p class="no-data-msg">No sheet found in export file.</p>';
  }

  // ── Backtest tab ──────────────────────────────────────────────────────────
  if (dedicatedBtSheet) {
    // Single mode: show last 12 months; multi/all: show all (already bounded per column)
    const btRows = isSingle ? dedicatedBtSheet.body.slice(-12) : dedicatedBtSheet.body;
    $("backtestTableWrap").innerHTML = buildTable(btRows, dedicatedBtSheet.headers);
  } else if (mainSheet) {
    const { headers, body } = mainSheet;
    const backtestRows = body.filter(r => r["Actual"] != null && r["Actual"] !== "");
    const backtestHeaders = headers.filter(h => h !== "Forecast" && h !== "Lower_CI" && h !== "Upper_CI");
    $("backtestTableWrap").innerHTML = backtestRows.length
      ? buildTable(backtestRows, backtestHeaders)
      : '<p class="no-data-msg">No historical data rows found in export file.</p>';
  } else {
    $("backtestTableWrap").innerHTML = '<p class="no-data-msg">No sheet found in export file.</p>';
  }

  // Model comparison — build from JSON since there's no metrics sheet
  $("modelCompTableWrap").innerHTML = buildModelCompFromJson(data, isSingle);
}

function findSheet(sheetMap, keywords) {
  for (const kw of keywords) {
    // Support anchored regex patterns like "^forecast$"
    if (kw.startsWith("^") || kw.endsWith("$")) {
      const re = new RegExp(kw, "i");
      const key = Object.keys(sheetMap).find(k => re.test(k));
      if (key) return sheetMap[key];
    } else {
      const key = Object.keys(sheetMap).find(k => k.includes(kw));
      if (key) return sheetMap[key];
    }
  }
  return null;
}

function renderTablesFromJson(data, isSingle) {
  $("forecastTableWrap").innerHTML  = '<p class="no-data-msg">Download the Excel file to view the full forecast table.</p>';
  $("backtestTableWrap").innerHTML  = '<p class="no-data-msg">Download the Excel file to view backtest results.</p>';
  $("modelCompTableWrap").innerHTML = buildModelCompFromJson(data, isSingle);
}

function buildModelCompFromJson(data, isSingle) {
  const rows = [];

  if (isSingle) {
    const allModels = data.all_models || [];
    if (allModels.length > 0) {
      allModels.forEach(m => {
        rows.push({
          "Rank":       m.rank,
          "Model":      m.model + (m.rank === 1 ? " ⭐" : ""),
          "Best Model": m.rank === 1 ? "✓ Best" : "",
          "MAPE (%)":    m.mape != null ? m.mape.toFixed(2) + "%" : "—",
          "CV MAPE (%)": m.cv_mape != null ? m.cv_mape.toFixed(2) + "%" : "—",
          "RMSE":        m.rmse != null ? fmtNum(m.rmse) : "—",
          "MAE":         m.mae != null ? fmtNum(m.mae) : "—",
          "SMAPE (%)":   m.smape != null ? m.smape.toFixed(2) + "%" : "—",
          "MASE":        m.mase != null ? m.mase.toFixed(3) : "—",
          "Dir. Acc":    m.directional_acc != null ? (m.directional_acc * 100).toFixed(1) + "%" : "—",
          "Confidence":  m.confidence != null ? m.confidence.toFixed(1) + "%" : "—",
        });
      });
    } else {
      rows.push({
        "Rank":       1,
        "Model":      (data.best_model || "—") + " ⭐",
        "Best Model": "✓ Best",
        "MAPE (%)":    "—",
        "CV MAPE (%)": "—",
        "RMSE":        "—",
        "MAE":         "—",
        "SMAPE (%)":   "—",
        "MASE":        "—",
        "Dir. Acc":    "—",
        "Confidence":  data.confidence_score != null ? data.confidence_score.toFixed(1) + "%" : "—",
      });
    }
  } else {
    (data.results || []).forEach(r => {
      const allModels = r.all_models || [];
      if (allModels.length > 0) {
        allModels.forEach(m => {
          rows.push({
            "Column":     r.column || "—",
            "Rank":       m.rank,
            "Model":      m.model + (m.rank === 1 ? " ⭐" : ""),
            "Best Model": m.rank === 1 ? "✓ Best" : "",
            "MAPE (%)":    m.mape != null ? m.mape.toFixed(2) + "%" : "—",
            "CV MAPE (%)": m.cv_mape != null ? m.cv_mape.toFixed(2) + "%" : "—",
            "RMSE":        m.rmse != null ? fmtNum(m.rmse) : "—",
            "MAE":         m.mae != null ? fmtNum(m.mae) : "—",
            "SMAPE (%)":   m.smape != null ? m.smape.toFixed(2) + "%" : "—",
            "MASE":        m.mase != null ? m.mase.toFixed(3) : "—",
            "Dir. Acc":    m.directional_acc != null ? (m.directional_acc * 100).toFixed(1) + "%" : "—",
            "Confidence":  m.confidence != null ? m.confidence.toFixed(1) + "%" : "—",
          });
        });
      } else {
        rows.push({
          "Column":      r.column || "—",
          "Rank":        1,
          "Model":       (r.best_model || "—") + " ⭐",
          "Best Model":  "✓ Best",
          "MAPE (%)":    "—",
          "CV MAPE (%)": "—",
          "RMSE":        "—",
          "MAE":         "—",
          "SMAPE (%)":   "—",
          "MASE":        "—",
          "Dir. Acc":    "—",
          "Confidence":  r.confidence_score != null ? r.confidence_score.toFixed(1) + "%" : "—",
        });
      }
    });
  }

  if (!rows.length) return '<p class="no-data-msg">No model comparison data found.</p>';
  return buildTable(rows);
}

function buildExplanationCard(data, intent, isSingle) {
  let modelText, explanationTexts;

  if (isSingle) {
    modelText       = data.best_model  || "—";
    explanationTexts = [data.explanation].filter(Boolean);
  } else {
    const results   = data.results || [];
    const models    = [...new Set(results.map(r => r.best_model).filter(Boolean))];
    modelText       = models.length ? models.join(", ") : "—";
    explanationTexts = results.map(r => r.explanation).filter(Boolean);
  }

  // Build per-column diagnostics summary blocks
  let diagHtml = "";
  if (isSingle && S.fullDiag) {
    const d = S.fullDiag;
    const tPct = (Math.abs(d.trend_strength) * 100).toFixed(0);
    const sPct = (d.seasonality_strength * 100).toFixed(0);
    diagHtml = `
    <h3>Diagnostics Summary</h3>
    <div class="diag-summary-grid">
      <div class="diag-item"><span class="diag-label">Column</span><span>${d.column}</span></div>
      <div class="diag-item"><span class="diag-label">Trend</span><span>${d.trend_direction} &nbsp;<em>(${tPct}% strength)</em></span></div>
      <div class="diag-item"><span class="diag-label">Seasonality</span><span>${sPct > 30 ? "Present" : "Weak"} &nbsp;<em>(${sPct}% strength)</em></span></div>
      <div class="diag-item"><span class="diag-label">Outliers</span><span>${d.outlier_count} detected</span></div>
    </div>`;
  } else if (!isSingle && S.fullDiag) {
    const d = S.fullDiag;
    const tPct = (Math.abs(d.trend_strength) * 100).toFixed(0);
    const sPct = (d.seasonality_strength * 100).toFixed(0);
    diagHtml = `
    <h3>Diagnostics Reference Column</h3>
    <p class="diag-note">Full analysis was run on: <strong>${d.column}</strong> —
       trend ${d.trend_direction} (${tPct}%), seasonality ${sPct > 30 ? "present" : "weak"} (${sPct}%),
       ${d.outlier_count} outlier(s).</p>`;
  }

  // Model selection rationale: decode common model names
  const modelRationale = {
    SmartEnsemble: "Smart Ensemble combines the top-performing models (ETS, AutoSARIMA, LightGBM, AutoARIMA) using inverse-MAPE weighting — models with lower error get higher weight. This produces forecasts that capture both trend evolution AND seasonal shape simultaneously, ensuring year-over-year growth varies naturally rather than repeating the same cycle.",
    LightGBM: "LightGBM uses gradient-boosted decision trees with rich feature engineering: lag values (t-1 to t-12), rolling means/stds (3, 6, 12-period windows), month-of-year, quarter, and YoY growth features. Excellent for FMCG data with non-linear demand patterns, promotional effects, and irregular seasonal shapes.",
    STLEnsemble: "STL Ensemble decomposes your historical data into Trend + Seasonal + Residual using STL (Seasonal-Trend decomposition via LOESS), forecasts the deseasonalized trend with ARIMA, then replays your exact historical seasonal shape — scaled forward. Best choice for FMCG data with strong, repeating seasonal peaks.",
    SeasonalLinear: "Seasonal Linear Regression fits a Ridge regression with Fourier (sine/cosine) features that encode the average month-by-month seasonal pattern across all historical years. Complements STL Ensemble — STL replays the last cycle; SeasonalLinear learns the average pattern from all years.",
    SeasonalNaive: "SeasonalNaive repeats the same-period value from the prior cycle. It is chosen when strong recurring seasonality dominates the series and no additional trend model improves accuracy in backtesting.",
    ARIMA:  "ARIMA captures autocorrelation and moving-average patterns. It is selected when the series shows non-seasonal dependence structure and stationarity after differencing.",
    AutoARIMA: "AutoARIMA automatically searches for the best ARIMA order using information criteria. Best for trend-driven series without strong seasonality.",
    SARIMA: "SARIMA extends ARIMA with seasonal differencing terms. It is chosen when both trend-based autocorrelation and seasonality are statistically significant.",
    AutoSARIMA: "AutoSARIMA automatically selects the best seasonal ARIMA order. Good for seasonal series when STL Ensemble and ETS underperform on the backtest.",
    SeasonalAutoARIMA: "SeasonalAutoARIMA searches for the best ARIMA order with seasonal components. Similar to AutoSARIMA with a broader search.",
    ETS:    "ETS (Exponential Smoothing) models level, trend, and seasonality via weighted averages. It is chosen when the series exhibits smooth dynamics without sharp structural breaks.",
    Prophet:"Prophet decomposes trend, seasonality, and holiday effects using Fourier series internally. It is selected when the series shows flexible non-linear growth or broad seasonal swings.",
    Naive:  "Naive uses the last observed value as the forecast. It is the benchmark when no model materially outperforms it in backtesting.",
  };
  const firstModel = modelText.split(",")[0].trim().replace(" ⭐", "");
  const rationale  = modelRationale[firstModel] || "";

  $("explanationCard").innerHTML = `
    <div class="card-header"><h2>Forecast Explanation</h2></div>
    <h3>Query Understood</h3>
    <p>${intent.interpretation_summary || intent.raw_query}</p>
    <h3>Model(s) Selected</h3>
    <p class="model-name-pill"><strong>${modelText}</strong></p>
    ${rationale ? `<p class="model-rationale">${rationale}</p>` : ""}
    ${explanationTexts.length ? `<h3>Model Reasoning</h3>${explanationTexts.map(t => `<p>${t.replace(/\n\n/g, "</p><p>")}</p>`).join("")}` : ""}
    <h3>Dataset Info</h3>
    <p>Frequency: <strong>${S.basicDiag?.frequency_label || "—"}</strong> &nbsp;|&nbsp;
       Rows: <strong>${S.basicDiag?.total_rows?.toLocaleString() || "—"}</strong> &nbsp;|&nbsp;
       Missing strategy: <strong>${strategyLabel(S.missingStrategy)}</strong></p>
    ${diagHtml}
  `;
}

// ══════════════════════════════════════════════════════
// RE-RUN WITH DIFFERENT MODEL
// ══════════════════════════════════════════════════════

function populateRerunCard(data, isSingle) {
  const colSelect = $("rerunColumnSelect");

  if (isSingle) {
    // One column: show just that column (no "All Columns" option for single mode)
    const col   = data.column || "";
    const model = data.best_model || "Auto";
    colSelect.innerHTML =
      `<option value="${col}">${col}  (current: ${model})</option>`;
  } else {
    const results = data.results || [];
    colSelect.innerHTML =
      `<option value="__all__">All Columns</option>` +
      results.map(r =>
        `<option value="${r.column}">${r.column}  (current: ${r.best_model || "Auto"})</option>`
      ).join("");
  }
}

// ── Unified re-run handler ───────────────────────────────────────────
const _rerunBtnEl = $("rerunBtn");
if (_rerunBtnEl) _rerunBtnEl.addEventListener("click", async () => {
  const colName = $("rerunColumnSelect").value;   // "__all__" or a column name
  const model   = $("rerunModelSelect").value || null;
  const runAll  = (colName === "__all__");

  if (!S.lastForecastBody || !S.lastForecastEndpoint) {
    toast("No previous forecast found. Run a forecast first.", "error");
    return;
  }

  const btn = $("rerunBtn");
  btn.disabled    = true;
  btn.textContent = "Running…";

  if (runAll) {
    // ── Re-run every column with the chosen model ──
    const body     = { ...S.lastForecastBody, forced_model: model || undefined };
    const endpoint = S.lastForecastEndpoint;

    show("resultsLoading");
    hide("resultsTabs");
    setStatus(`Re-running all columns with ${model || "Auto"}…`);

    try {
      const res     = await fetch(endpoint, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(body),
      });
      const resData = await res.json();
      if (!res.ok) throw new Error(resData.detail || "Re-run failed");

      S.forecastResult = resData;
      S.exportPath     = resData.export_path || resData.output_path || null;

      hide("resultsLoading");
      await populateResults(resData, S.lastForecastIntent);
      show("resultsTabs");
      setStatus("Done");
      toast(`Re-run complete with ${model || "Auto"}!`, "success");
    } catch (err) {
      hide("resultsLoading");
      setStatus("Error");
      toast(err.message, "error");
      $("resultsLoading").innerHTML =
        `<p style="color:var(--danger);padding:24px">Error: ${err.message}</p>`;
      show("resultsLoading");
    }

  } else {
    // ── Re-run a single specific column ────────────────
    setStatus(`Re-running ${colName} with ${model || "Auto"}…`);

    const body = {
      upload_id:           S.uploadId,
      sheet_name:          S.sheetName || undefined,
      user_query:          S.lastForecastBody.user_query,
      missing_strategy:    S.missingStrategy,
      include_ci:          S.includeCi,
      include_plots:       true,
      include_explanation: true,
      evaluation_horizon:  12,
      target_column:       colName,
      forced_model:        model || undefined,
    };

    try {
      const res     = await fetch("/forecast/single", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(body),
      });
      const resData = await res.json();
      if (!res.ok) throw new Error(resData.detail || "Re-run failed");

      if (S.forecastResult?.results) {
        // Patch this column into the multi-result list
        const idx = S.forecastResult.results.findIndex(r => r.column === colName);
        const patched = {
          column:           colName,
          best_model:       resData.best_model,
          confidence_score: resData.confidence_score,
          export_path:      resData.export_path,
          plot_paths:       resData.plot_paths || {},
          explanation:      resData.explanation || "",
          all_models:       resData.all_models || [],
        };
        if (idx >= 0) {
          S.forecastResult.results[idx] = patched;
        } else {
          S.forecastResult.results.push(patched);
        }
      } else {
        S.forecastResult = resData;
        S.lastForecastIntent = { ...S.lastForecastIntent, mode: "single" };
      }

      S.exportPath = resData.export_path || resData.output_path || null;
      hide("resultsLoading");
      await populateResults(S.forecastResult, S.lastForecastIntent);
      show("resultsTabs");
      setStatus("Done");
      toast(`${colName} re-run complete with ${model || "Auto"}`, "success");
    } catch (err) {
      setStatus("Error");
      toast(err.message, "error");
    }
  }

  btn.disabled    = false;
  btn.textContent = "Re-run →";
});
// ══════════════════════════════════════════════════════
// INIT
// ══════════════════════════════════════════════════════

(function init() {
  goStep("upload");
  setStatus("Ready");
})();