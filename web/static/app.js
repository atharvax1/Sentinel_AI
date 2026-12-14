const RULES = {
  stop_line_crossing: "Stop-line crossing",
  possible_wrong_way: "Wrong way",
  no_helmet: "No helmet",
};

const form = document.querySelector("#analyze-form");
const fileInput = document.querySelector("#video");
const fileLabel = document.querySelector("#file-label");
const drop = document.querySelector("#drop");
const confidence = document.querySelector("#confidence");
const confidenceValue = document.querySelector("#confidence-value");
const runButton = document.querySelector("#run");
const formError = document.querySelector("#form-error");
const results = document.querySelector("#results");
const progress = document.querySelector("#progress");
const progressBar = document.querySelector("#progress-bar");
const statusLine = document.querySelector("#status");
const warnings = document.querySelector("#warnings");
const preview = document.querySelector("#preview");
const metrics = document.querySelector("#metrics");
const tableWrap = document.querySelector("#table-wrap");
const eventRows = document.querySelector("#event-rows");
const csvLink = document.querySelector("#csv-link");
const player = document.querySelector("#player");

let pollTimer = 0;
let busy = false;

confidence.addEventListener("input", () => {
  confidenceValue.textContent = Number(confidence.value).toFixed(2);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileLabel.textContent = file ? file.name : "MP4, MOV, AVI, or MKV";
  if (file) startAnalysis();
});

["dragenter", "dragover"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.add("hot");
  });
});
["dragleave", "drop"].forEach((name) => {
  drop.addEventListener(name, (event) => {
    event.preventDefault();
    drop.classList.remove("hot");
  });
});
drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  fileLabel.textContent = file.name;
  startAnalysis();
});

function field(id) {
  return document.querySelector(id);
}

function showError(message) {
  formError.hidden = !message;
  formError.textContent = message || "";
}

function renderJob(job) {
  results.hidden = false;
  statusLine.textContent = job.message || job.status;
  const total = Number(job.total) || 0;
  const frame = Number(job.frame) || 0;
  if (job.status === "running" && total === 0) {
    progress.classList.add("indeterminate");
  } else {
    progress.classList.remove("indeterminate");
    const ratio = job.status === "done" ? 1 : total ? Math.min(frame / total, 1) : 0;
    progressBar.style.width = `${Math.round(ratio * 100)}%`;
  }
  warnings.innerHTML = "";
  (job.warnings || []).forEach((text) => {
    const note = document.createElement("p");
    note.className = "warning";
    note.textContent = text;
    warnings.appendChild(note);
  });
  if (job.error) showError(job.error);
  if (job.preview) {
    preview.hidden = false;
    preview.src = `/api/jobs/${job.id}/preview.jpg?t=${frame}`;
  }
  const done = job.status === "done";
  metrics.hidden = !done;
  if (done) {
    metrics.innerHTML = "";
    Object.entries(RULES).forEach(([rule, label]) => {
      const card = document.createElement("article");
      const count = document.createElement("strong");
      count.textContent = String((job.rule_counts || {})[rule] || 0);
      const name = document.createElement("span");
      name.textContent = label;
      card.append(count, name);
      metrics.appendChild(card);
    });
    const rows = job.rows || [];
    tableWrap.hidden = false;
    eventRows.innerHTML = "";
    if (!rows.length) {
      const empty = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 7;
      cell.textContent = "No candidate events were logged.";
      empty.appendChild(cell);
      eventRows.appendChild(empty);
    }
    rows.forEach((row) => {
      const tr = document.createElement("tr");
      const evidence = String(row.evidence_image || "").split(/[/\\]/).pop();
      const values = [
        row.timestamp,
        row.frame,
        row.track_id,
        RULES[row.rule] || row.rule,
        row.vehicle_class,
        row.confidence,
      ];
      values.forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value ?? "";
        tr.appendChild(cell);
      });
      const still = document.createElement("td");
      if (evidence) {
        const image = document.createElement("img");
        image.alt = "";
        image.src = `/api/jobs/${job.id}/evidence/${encodeURIComponent(evidence)}`;
        still.appendChild(image);
      }
      tr.appendChild(still);
      eventRows.appendChild(tr);
    });
    csvLink.href = `/api/jobs/${job.id}/events.csv`;
    player.hidden = false;
    const source = `/api/jobs/${job.id}/video`;
    if (player.getAttribute("src") !== source) player.src = source;
  }
}

async function poll(jobId) {
  window.clearTimeout(pollTimer);
  sessionStorage.setItem("sentinel-job", jobId);
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    if (!response.ok) throw new Error("The analysis could not be found.");
    const job = await response.json();
    renderJob(job);
    if (job.status === "queued" || job.status === "running") {
      pollTimer = window.setTimeout(() => poll(jobId), 900);
      return;
    }
    busy = false;
    runButton.disabled = false;
    runButton.textContent = "Analyze video";
    if (job.status === "error") showError(job.error || "Analysis failed.");
  } catch (error) {
    busy = false;
    runButton.disabled = false;
    runButton.textContent = "Analyze video";
    showError(error.message);
    sessionStorage.removeItem("sentinel-job");
  }
}

async function startAnalysis() {
  if (busy) return;
  showError("");
  const file = fileInput.files[0];
  if (!file) {
    showError("Choose a video first.");
    return;
  }
  const body = new FormData();
  body.append("video", file);
  body.append("confidence", confidence.value);
  body.append("stop_enabled", field("#stop-enabled").checked ? "true" : "false");
  body.append("wrong_enabled", field("#wrong-enabled").checked ? "true" : "false");
  body.append("helmet_enabled", field("#helmet-enabled").checked ? "true" : "false");
  body.append("require_two_wheeler", field("#require-bike").checked ? "true" : "false");
  ["x1", "y1", "x2", "y2"].forEach((key) => body.append(key, field(`#${key}`).value));
  busy = true;
  runButton.disabled = true;
  runButton.textContent = "Starting…";
  results.hidden = false;
  metrics.hidden = true;
  tableWrap.hidden = true;
  player.hidden = true;
  preview.hidden = true;
  progress.classList.add("indeterminate");
  progressBar.style.width = "35%";
  statusLine.textContent = "Uploading video";
  results.scrollIntoView({ behavior: "smooth", block: "nearest" });
  try {
    const response = await fetch("/api/analyze", { method: "POST", body });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || "Upload failed.");
    runButton.textContent = "Analyzing…";
    poll(payload.id);
  } catch (error) {
    busy = false;
    runButton.disabled = false;
    runButton.textContent = "Analyze video";
    showError(error.message);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  startAnalysis();
});

async function loadConfig() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) return;
    const config = await response.json();
    confidence.value = config.confidence;
    confidenceValue.textContent = Number(config.confidence).toFixed(2);
    field("#stop-enabled").checked = config.stop_enabled;
    field("#wrong-enabled").checked = config.wrong_enabled;
    field("#helmet-enabled").checked = config.helmet_enabled;
    field("#require-bike").checked = config.require_two_wheeler;
    ["x1", "y1", "x2", "y2"].forEach((key) => {
      field(`#${key}`).value = config[key];
    });
  } catch (_error) {
    /* The form already has the same defaults as config.yaml. */
  }
}

loadConfig();
const savedJob = sessionStorage.getItem("sentinel-job");
if (savedJob) poll(savedJob);
