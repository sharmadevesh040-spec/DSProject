const apiUrlInput = document.getElementById("apiUrlInput");
const checkHealthBtn = document.getElementById("checkHealthBtn");
const healthBadge = document.getElementById("healthBadge");
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const dropText = document.getElementById("dropText");
const captionInput = document.getElementById("captionInput");
const gradcamToggle = document.getElementById("gradcamToggle");
const verifyBtn = document.getElementById("verifyBtn");
const statusMsg = document.getElementById("statusMsg");
const resultsSection = document.getElementById("resultsSection");

let selectedFile = null;
let selectedPreviewUrl = null;
let captionFromDemo = false;

const VERDICT_DESCRIPTIONS = {
  AUTHENTIC: "Visual, forensic, and contextual signals align with genuine media.",
  MANIPULATED: "Evidence indicates post-capture editing, splicing, or out-of-context reuse.",
  SYNTHETIC: "Strong indicators of AI-generated visual or multimodal synthesis.",
  UNVERIFIABLE: "Signals are weak, incomplete, or conflicting; manual verification advised.",
};

function getApiBase() {
  return apiUrlInput.value.trim().replace(/\/+$/, "");
}

// Auto-switch to local FastAPI when previewing locally
if (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") {
  apiUrlInput.value = "http://127.0.0.1:8000";
}

async function checkHealth() {
  healthBadge.textContent = "Checking...";
  healthBadge.className = "badge badge-warn";
  try {
    const resp = await fetch(`${getApiBase()}/health`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    healthBadge.textContent = `Connected (${data.backbone || "CLIP"}, logs: ${data.db_records ?? 0})`;
    healthBadge.className = "badge badge-ok";
  } catch (err) {
    healthBadge.textContent = "Backend Offline / Warming Up";
    healthBadge.className = "badge badge-err";
  }
}

function setSelectedFile(file, isDemo = false) {
  selectedFile = file;
  if (selectedPreviewUrl) URL.revokeObjectURL(selectedPreviewUrl);
  selectedPreviewUrl = URL.createObjectURL(file);
  previewImg.src = selectedPreviewUrl;
  previewImg.classList.remove("hidden");
  dropText.textContent = `${file.name} (${Math.round(file.size / 1024)} KB)`;
  if (!isDemo && captionFromDemo) {
    captionInput.value = "";
    captionFromDemo = false;
  }
  resultsSection.classList.add("hidden");
  statusMsg.textContent = "";
  verifyBtn.disabled = false;
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.style.borderColor = "#3b82f6";
});
dropZone.addEventListener("dragleave", () => {
  dropZone.style.borderColor = "#334155";
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.style.borderColor = "#334155";
  if (e.dataTransfer.files.length) setSelectedFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) setSelectedFile(fileInput.files[0]);
});

function buildCanvasDemo(kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");

  if (kind === "spliced") {
    const grad = ctx.createLinearGradient(0, 0, 224, 224);
    grad.addColorStop(0, "#466e8c");
    grad.addColorStop(1, "#6e968c");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 224, 224);
    // High-contrast noisy splice block
    for (let y = 40; y < 110; y += 2) {
      for (let x = 50; x < 130; x += 2) {
        const r = (x * 37 + y * 13) % 255;
        const g = (x * 17 + y * 53) % 255;
        const b = (x * 71 + y * 29) % 255;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x, y, 2, 2);
      }
    }
    canvas.toBlob((blob) => {
      setSelectedFile(new File([blob], "demo_spliced.jpg", { type: "image/jpeg" }), true);
      captionInput.value = "BREAKING!! SHOCKING COVERUP EXPOSED AT THE PORT!! SHARE NOW!!";
      captionFromDemo = true;
    }, "image/jpeg", 0.96);
  } else {
    const skyGrad = ctx.createLinearGradient(0, 0, 0, 140);
    skyGrad.addColorStop(0, "#cfe2ff");
    skyGrad.addColorStop(1, "#eaf3ff");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, 224, 224);

    const grassGrad = ctx.createLinearGradient(0, 140, 0, 224);
    grassGrad.addColorStop(0, "#3b7d54");
    grassGrad.addColorStop(1, "#25583a");
    ctx.fillStyle = grassGrad;
    ctx.fillRect(0, 138, 224, 86);

    const sunGrad = ctx.createRadialGradient(170, 48, 2, 170, 48, 28);
    sunGrad.addColorStop(0, "#ffe066");
    sunGrad.addColorStop(0.6, "#f7c948");
    sunGrad.addColorStop(1, "rgba(247, 201, 72, 0)");
    ctx.fillStyle = sunGrad;
    ctx.beginPath();
    ctx.arc(170, 48, 28, 0, Math.PI * 2);
    ctx.fill();
    canvas.toBlob((blob) => {
      setSelectedFile(new File([blob], "demo_claim.png", { type: "image/png" }), true);
      captionInput.value = "NASA and NOAA confirmed that 2023 was the warmest calendar year on record globally since 1880.";
      captionFromDemo = true;
    }, "image/png");
  }
}

document.getElementById("demoSplicedBtn").addEventListener("click", () => buildCanvasDemo("spliced"));
document.getElementById("demoClaimBtn").addEventListener("click", () => buildCanvasDemo("claim"));
captionInput.addEventListener("input", () => {
  captionFromDemo = false;
});
document.getElementById("clearCaptionBtn").addEventListener("click", () => {
  captionInput.value = "";
  captionFromDemo = false;
});

verifyBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  verifyBtn.disabled = true;
  statusMsg.textContent = "Running multimodal forensic & RAG pipeline on backend (may take ~15-30s on cold start)...";

  try {
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("caption", captionInput.value || "");
    form.append("include_gradcam", gradcamToggle.checked ? "true" : "false");

    const resp = await fetch(`${getApiBase()}/verify`, { method: "POST", body: form });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    const data = await resp.json();
    renderResults(data);
    statusMsg.textContent = "Verification complete.";
    checkHealth();
  } catch (err) {
    statusMsg.textContent = `Verification failed: ${err.message}`;
  } finally {
    verifyBtn.disabled = false;
  }
});

function renderResults(data) {
  resultsSection.classList.remove("hidden");
  const verdict = data.verdict || "UNVERIFIABLE";
  const conf = Number(data.confidence || 0);
  const fusionEv = data.modules?.fusion?.evidence || {};
  const explainEv = data.modules?.explain?.evidence || {};
  const vis = data.visuals_b64 || {};

  const vCard = document.getElementById("verdictCard");
  vCard.className = `verdict-card verdict-${verdict}`;
  document.getElementById("verdictTitle").textContent = verdict;
  document.getElementById("verdictDesc").textContent = VERDICT_DESCRIPTIONS[verdict] || "";
  document.getElementById("confPct").textContent = `${(conf * 100).toFixed(1)}%`;
  document.getElementById("riskVal").textContent = Number(fusionEv.calibrated_inauthentic_probability ?? 0.5).toFixed(2);
  document.getElementById("latencyVal").textContent = `${Math.round(data.total_time_ms || 0)} ms`;
  document.getElementById("recordIdVal").textContent = data.record_id ?? "—";
  document.getElementById("confBar").style.width = `${Math.min(100, Math.max(0, conf * 100))}%`;

  document.getElementById("visOriginal").src = selectedPreviewUrl || "";
  document.getElementById("visGradcam").src = vis.gradcam_png_b64
    ? `data:image/png;base64,${vis.gradcam_png_b64}`
    : "";
  document.getElementById("visEla").src = vis.ela_png_b64
    ? `data:image/png;base64,${vis.ela_png_b64}`
    : "";

  const tbody = document.getElementById("signalTableBody");
  tbody.innerHTML = "";
  for (const row of explainEv.signal_breakdown || []) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.label}</td>
      <td><code>${Number(row.score).toFixed(2)}</code></td>
      <td><code>${(Number(row.weight) * 100).toFixed(1)}%</code></td>
      <td><code>${Number(row.weighted_contribution).toFixed(3)}</code></td>
      <td>${(row.flags || []).join(", ")}</td>
    `;
    tbody.appendChild(tr);
  }

  document.getElementById("explanationText").textContent = data.explanation || "";
  document.getElementById("rawEvidenceJson").textContent = JSON.stringify(
    {
      crossverify: data.modules?.crossverify?.evidence,
      metadata: data.modules?.metadata?.evidence,
    },
    null,
    2
  );
}

async function loadHistory() {
  const tbody = document.getElementById("historyTableBody");
  tbody.innerHTML = "<tr><td colspan='10'>Loading...</td></tr>";
  try {
    const resp = await fetch(`${getApiBase()}/history?limit=50`);
    const data = await resp.json();
    const rows = data.records || [];
    if (!rows.length) {
      tbody.innerHTML = "<tr><td colspan='10'>No logged verifications yet.</td></tr>";
      return;
    }
    tbody.innerHTML = "";
    for (const r of rows) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${r.id}</td>
        <td>${(r.timestamp || "").slice(0, 19)}</td>
        <td>${r.filename || ""}</td>
        <td><strong>${r.verdict}</strong></td>
        <td>${(Number(r.confidence || 0) * 100).toFixed(1)}%</td>
        <td>${Number(r.image_score ?? 0).toFixed(2)}</td>
        <td>${Number(r.ela_score ?? 0).toFixed(2)}</td>
        <td>${Number(r.metadata_score ?? 0).toFixed(2)}</td>
        <td>${Number(r.text_score ?? 0).toFixed(2)}</td>
        <td>${Number(r.crossverify_score ?? 0).toFixed(2)}</td>
      `;
      tbody.appendChild(tr);
    }
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan='10'>Could not load history: ${err.message}</td></tr>`;
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "history") loadHistory();
  });
});

checkHealthBtn.addEventListener("click", checkHealth);
document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistory);
checkHealth();
