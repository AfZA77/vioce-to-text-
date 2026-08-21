const form = document.getElementById("jobForm");
const audioInput = document.getElementById("audio");
const fileName = document.getElementById("fileName");
const speakers = document.getElementById("speakers");
const customSpeakerField = document.getElementById("customSpeakerField");
const progressList = document.getElementById("progressList");
const historyList = document.getElementById("historyList");
const statusBadge = document.getElementById("statusBadge");
const transcript = document.getElementById("transcript");
const copyButton = document.getElementById("copyButton");
const translateButton = document.getElementById("translateButton");
const startButton = document.getElementById("startButton");
const translation = document.getElementById("translation");
const summary = document.getElementById("summary");
const detailedSummary = document.getElementById("detailedSummary");

const downloads = {
  clean: document.getElementById("cleanDownload"),
  timestamp: document.getElementById("timestampDownload"),
  speaker: document.getElementById("speakerDownload"),
  english: document.getElementById("englishDownload"),
  summary: document.getElementById("summaryDownload"),
  detailed_summary: document.getElementById("detailedSummaryDownload"),
};

let pollTimer = null;
let currentJobId = null;
let currentHistoryId = null;

audioInput.addEventListener("change", () => {
  fileName.textContent = audioInput.files[0]?.name || "Choose Audio File";
});

document.addEventListener("DOMContentLoaded", () => {
  loadHistory();
});

speakers.addEventListener("change", () => {
  customSpeakerField.classList.toggle("hidden", speakers.value !== "custom");
});

copyButton.addEventListener("click", async () => {
  if (!transcript.textContent.trim()) return;
  await navigator.clipboard.writeText(transcript.textContent);
});

translateButton.addEventListener("click", async () => {
  if (!currentJobId && !currentHistoryId) return;
  translateButton.disabled = true;
  addProgress("Translating transcript to English...");

  try {
    const url = currentJobId
      ? `/api/jobs/${currentJobId}/translate`
      : `/api/history/${currentHistoryId}/translate`;
    const response = await fetch(url, {
      method: "POST",
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.error || "Translation failed.");
    }

    translation.textContent = payload.translation;
    summary.textContent = payload.summary;
    detailedSummary.textContent = payload.detailed_summary;
    setDownload(downloads.english, payload.download || payload.outputs?.english);
    setDownload(downloads.summary, payload.summary_download || payload.outputs?.summary);
    setDownload(
      downloads.detailed_summary,
      payload.detailed_summary_download || payload.outputs?.detailed_summary
    );
    addProgress("English translation and summaries completed.");
    loadHistory();
  } catch (error) {
    addProgress(error.message);
  } finally {
    translateButton.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resetUi();

  const formData = new FormData(form);
  setStatus("running", "Running");
  startButton.disabled = true;

  try {
    const response = await fetch("/api/jobs", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.error || "Unable to start job.");
    }

    currentJobId = payload.job_id;
    currentHistoryId = null;
    pollJob(payload.job_id);
  } catch (error) {
    setStatus("failed", "Failed");
    addProgress(error.message);
    startButton.disabled = false;
  }
});

function pollJob(jobId) {
  pollTimer = window.setInterval(async () => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Unable to read job status.");
      }

      renderJob(payload);

      if (payload.status === "completed" || payload.status === "failed") {
        window.clearInterval(pollTimer);
        startButton.disabled = false;
        loadHistory();
      }
    } catch (error) {
      window.clearInterval(pollTimer);
      setStatus("failed", "Failed");
      addProgress(error.message);
      startButton.disabled = false;
    }
  }, 1200);
}

function renderJob(job) {
  setStatus(job.status, statusText(job.status));

  progressList.innerHTML = "";
  job.messages.forEach(addProgress);

  if (job.error) {
    addProgress(job.error);
  }

  if (job.transcript) {
    transcript.textContent = job.transcript;
    copyButton.disabled = false;
    translateButton.disabled = job.status !== "completed";
  }

  if (job.history_id) {
    currentHistoryId = job.history_id;
  }

  if (job.translation) {
    translation.textContent = job.translation;
  }

  if (job.summary) {
    summary.textContent = job.summary;
  }

  if (job.detailed_summary) {
    detailedSummary.textContent = job.detailed_summary;
  }

  setDownload(downloads.clean, job.outputs.clean);
  setDownload(downloads.timestamp, job.outputs.timestamp);
  setDownload(downloads.speaker, job.outputs.speaker);
  setDownload(downloads.english, job.outputs.english);
  setDownload(downloads.summary, job.outputs.summary);
  setDownload(downloads.detailed_summary, job.outputs.detailed_summary);
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history");
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Unable to load history.");
    }
    renderHistory(payload.items || []);
  } catch (error) {
    historyList.textContent = error.message;
  }
}

function renderHistory(items) {
  historyList.innerHTML = "";

  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = "No saved jobs yet.";
    historyList.appendChild(empty);
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "history-item";
    row.dataset.id = item.id;

    const title = document.createElement("span");
    title.className = "history-title";
    title.textContent = item.filename || item.id;

    const meta = document.createElement("span");
    meta.className = "history-meta";
    const model = item.settings?.model || "model";
    const speakers = item.settings?.speakers || "speakers";
    meta.textContent = `${item.created_at} | ${model} | speakers ${speakers} | ${item.elapsed}`;

    row.appendChild(title);
    row.appendChild(meta);
    row.addEventListener("click", () => loadHistoryItem(item.id));
    historyList.appendChild(row);
  });
}

async function loadHistoryItem(historyId) {
  try {
    const response = await fetch(`/api/history/${historyId}`);
    const item = await response.json();
    if (!response.ok) {
      throw new Error(item.error || "Unable to load history item.");
    }

    currentJobId = null;
    currentHistoryId = historyId;
    setStatus("completed", "History");
    progressList.innerHTML = "";
    addProgress(`Loaded saved job: ${item.filename}`);
    addProgress(`Completed in ${item.elapsed}`);

    transcript.textContent = item.transcript || "";
    translation.textContent = item.translation || "";
    summary.textContent = item.summary || "";
    detailedSummary.textContent = item.detailed_summary || "";
    copyButton.disabled = !item.transcript;
    translateButton.disabled = !item.transcript;

    setDownload(downloads.clean, item.outputs.clean);
    setDownload(downloads.timestamp, item.outputs.timestamp);
    setDownload(downloads.speaker, item.outputs.speaker);
    setDownload(downloads.english, item.outputs.english);
    setDownload(downloads.summary, item.outputs.summary);
    setDownload(downloads.detailed_summary, item.outputs.detailed_summary);
  } catch (error) {
    addProgress(error.message);
  }
}

function resetUi() {
  progressList.innerHTML = "";
  transcript.textContent = "";
  translation.textContent = "";
  summary.textContent = "";
  detailedSummary.textContent = "";
  currentHistoryId = null;
  copyButton.disabled = true;
  translateButton.disabled = true;
  Object.values(downloads).forEach((link) => setDownload(link, null));
}

function setStatus(status, text) {
  statusBadge.className = `status-badge ${status}`;
  statusBadge.textContent = text;
}

function statusText(status) {
  if (status === "completed") return "Completed";
  if (status === "failed") return "Failed";
  if (status === "running") return "Running";
  return "Ready";
}

function addProgress(message) {
  const item = document.createElement("li");
  item.textContent = message;
  progressList.appendChild(item);
}

function setDownload(link, href) {
  if (!href) {
    link.href = "#";
    link.classList.add("disabled");
    return;
  }
  link.href = href;
  link.classList.remove("disabled");
}
