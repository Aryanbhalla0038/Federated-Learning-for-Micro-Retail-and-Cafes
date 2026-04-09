const statusText = document.getElementById("statusText");
const cards = document.getElementById("cards");
const output = document.getElementById("jsonOutput");

function setStatus(message, isError = false) {
  statusText.textContent = message;
  statusText.style.color = isError ? "#a12c00" : "#1f1b17";
}

function renderCards(entries) {
  cards.innerHTML = "";
  entries.forEach((entry) => {
    const el = document.createElement("div");
    el.className = "card";
    el.innerHTML = `<div class="label">${entry.label}</div><div class="value">${entry.value}</div>`;
    cards.appendChild(el);
  });
}

async function postForm(url, formData) {
  const res = await fetch(url, { method: "POST", body: formData });
  const payload = await res.json();
  if (!res.ok) {
    throw new Error(payload.detail || "Request failed");
  }
  return payload;
}

document.getElementById("analyzeForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running analysis...");

  try {
    const data = await postForm("/api/analyze", formData);
    const selectedModel = data.forecast?.[0]?.model || "n/a";
    renderCards([
      { label: "Item", value: data.item },
      { label: "Rows Processed", value: data.rows_processed },
      { label: "Rows Extracted", value: data.rows_extracted },
      { label: "Model", value: selectedModel },
      { label: "XAI", value: (data.xai_explanation || "n/a").slice(0, 80) + "..." },
      { label: "Peak Hour", value: data.peaks.peak_hour ?? "n/a" },
      { label: "Peak Weekday", value: data.peaks.peak_weekday ?? "n/a" },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("benchmarkForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running benchmark...");

  try {
    const data = await postForm("/api/benchmark", formData);
    renderCards([
      { label: "Selected Item", value: data.selected_item || "n/a" },
      { label: "Model", value: data.forecast.model || "n/a" },
      { label: "Precision", value: data.extraction.precision },
      { label: "Recall", value: data.extraction.recall },
      { label: "F1", value: data.extraction.f1 },
      { label: "Forecast MAE", value: data.forecast.mae },
      { label: "Forecast RMSE", value: data.forecast.rmse },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Benchmark complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("ocrForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running OCR analysis...");

  try {
    const data = await postForm("/api/ocr-analyze", formData);
    renderCards([
      { label: "Rows Extracted", value: data.rows_extracted },
      { label: "Detected Item", value: data.item || "n/a" },
      { label: "OCR Text Size", value: (data.ocr_text || "").length },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("OCR analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("contextForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running context-aware forecast...");

  try {
    const data = await postForm("/api/context-forecast", formData);
    const first = data.forecast?.[0] || {};
    renderCards([
      { label: "Item", value: data.item || "n/a" },
      { label: "Model", value: first.model || "n/a" },
      { label: "Day-1 Forecast", value: first.prediction ?? "n/a" },
      { label: "Drivers", value: (data.drivers || []).length },
      { label: "XAI", value: (data.xai_explanation || "n/a").slice(0, 80) + "..." },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Context forecast complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("sentimentForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running code-mixed sentiment analysis...");

  try {
    const data = await postForm("/api/sentiment", formData);
    renderCards([
      { label: "Rows", value: data.rows_processed || 0 },
      { label: "High Priority", value: data.high_priority_count || 0 },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Sentiment analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("privateForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Generating private on-device insight...");

  try {
    const data = await postForm("/api/private-insight", formData);
    renderCards([
      { label: "Engine", value: data.engine || "n/a" },
      { label: "Message Size", value: (data.message || "").length },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Private insight generated.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("linguisticForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running deep linguistic analysis...");

  try {
    const data = await postForm("/api/linguistics", formData);
    const first = data.results?.[0] || {};
    renderCards([
      { label: "Rows", value: data.rows_processed || 0 },
      { label: "Top Intent", value: first.intent || "n/a" },
      { label: "Top Speech Act", value: first.speech_act || "n/a" },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Linguistic analysis complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("procurementForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Building agentic procurement plan...");

  try {
    const data = await postForm("/api/agentic-procurement", formData);
    const first = data.actions?.[0] || {};
    renderCards([
      { label: "Actions", value: data.action_count || 0 },
      { label: "Top Item", value: first.item || "n/a" },
      { label: "Approval", value: first.approval_status || "n/a" },
      { label: "XAI", value: (data.xai_explanation || first.xai_explanation || "n/a").slice(0, 80) + "..." },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Procurement plan ready for one-tap approval.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("comboForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Generating dynamic combo pricing...");

  try {
    const data = await postForm("/api/combo-pricing", formData);
    renderCards([
      { label: "Campaign", value: data.campaign_name || "n/a" },
      { label: "Discount %", value: data.discount_percent ?? "n/a" },
      { label: "Items", value: (data.combo_items || []).join(" + ") },
      { label: "XAI", value: (data.xai_explanation || "n/a").slice(0, 80) + "..." },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Dynamic combo offer generated.");
  } catch (error) {
    setStatus(error.message, true);
  }
});

document.getElementById("testbedForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(event.target);
  setStatus("Running live testbed simulation...");

  try {
    const data = await postForm("/api/live-testbed", formData);
    const cycles = data.cycles || [];
    const last = cycles.length ? cycles[cycles.length - 1] : {};
    renderCards([
      { label: "Total Messages", value: data.total_messages || 0 },
      { label: "Cycles", value: cycles.length },
      { label: "Last Top Item", value: last.top_item || "n/a" },
      { label: "Last XAI", value: (last.xai_explanation || "n/a").slice(0, 80) + "..." },
    ]);
    output.textContent = JSON.stringify(data, null, 2);
    setStatus("Live testbed simulation complete.");
  } catch (error) {
    setStatus(error.message, true);
  }
});
