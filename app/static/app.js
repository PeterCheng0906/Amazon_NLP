const messageInput = document.querySelector("#messageInput");
const analyzeButton = document.querySelector("#analyzeButton");
const errorBox = document.querySelector("#errorBox");
const resultsSection = document.querySelector("#resultsSection");
const sentimentValue = document.querySelector("#sentimentValue");
const intentValue = document.querySelector("#intentValue");
const urgencyValue = document.querySelector("#urgencyValue");
const sentimentConfidence = document.querySelector("#sentimentConfidence");
const intentConfidence = document.querySelector("#intentConfidence");
const confidenceValue = document.querySelector("#confidenceValue");
const toneValue = document.querySelector("#toneValue");
const replyText = document.querySelector("#replyText");
const nextStepText = document.querySelector("#nextStepText");
const safetyList = document.querySelector("#safetyList");
const casesList = document.querySelector("#casesList");
const retrievalWarning = document.querySelector("#retrievalWarning");

function titleCase(value) {
  if (!value) return "-";
  return String(value)
    .replaceAll("_", " ")
    .replace(/\w\S*/g, (word) => word.charAt(0).toUpperCase() + word.slice(1));
}

function formatPercent(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return null;
  return `${Math.round(value * 100)}%`;
}

function setLoading(isLoading) {
  analyzeButton.disabled = isLoading;
  analyzeButton.classList.toggle("loading", isLoading);
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function renderSafetyNotes(notes) {
  safetyList.innerHTML = "";
  for (const note of notes || []) {
    const item = document.createElement("li");
    item.textContent = note;
    safetyList.appendChild(item);
  }
}

function renderCases(cases) {
  casesList.innerHTML = "";
  if (!cases || cases.length === 0) {
    casesList.innerHTML = '<p class="muted">No similar cases to display.</p>';
    return;
  }

  for (const item of cases) {
    const card = document.createElement("article");
    card.className = "case-card";
    const score = formatPercent(item.similarity_score);

    const topline = document.createElement("div");
    topline.className = "case-topline";
    const rank = document.createElement("span");
    rank.textContent = `Case ${item.rank ?? ""}`;
    const similarity = document.createElement("span");
    similarity.className = "score";
    similarity.textContent = score ? `${score} similar` : "Similarity unavailable";
    topline.append(rank, similarity);

    const snippet = document.createElement("p");
    snippet.textContent = item.snippet || "Review text unavailable.";

    const labels = document.createElement("div");
    labels.className = "label-row";
    const labelValues = [
      `Rating: ${item.rating ?? "-"}`,
      titleCase(item.sentiment_label),
      titleCase(item.intent_label),
      titleCase(item.urgency_label),
    ];
    for (const value of labelValues) {
      const chip = document.createElement("span");
      chip.className = "label-chip";
      chip.textContent = value;
      labels.appendChild(chip);
    }

    card.append(topline, snippet, labels);
    casesList.appendChild(card);
  }
}

function renderResults(data) {
  const sentimentPct = formatPercent(data.confidence?.sentiment);
  const intentPct = formatPercent(data.confidence?.intent);
  const availableConfidences = [data.confidence?.sentiment, data.confidence?.intent].filter(
    (value) => typeof value === "number" && !Number.isNaN(value),
  );
  const averageConfidence =
    availableConfidences.length > 0
      ? availableConfidences.reduce((total, value) => total + value, 0) / availableConfidences.length
      : null;

  sentimentValue.textContent = titleCase(data.sentiment_label);
  intentValue.textContent = titleCase(data.intent_label);
  urgencyValue.textContent = titleCase(data.urgency_label);
  sentimentConfidence.textContent = sentimentPct ? `${sentimentPct} sentiment confidence` : "confidence unavailable";
  intentConfidence.textContent = intentPct ? `${intentPct} intent confidence` : "confidence unavailable";
  confidenceValue.textContent = formatPercent(averageConfidence) || "-";
  toneValue.textContent = titleCase(data.support_response?.tone);
  replyText.textContent = data.support_response?.reply || "No response generated.";
  nextStepText.textContent = data.support_response?.recommended_next_step || "No next step generated.";
  renderSafetyNotes(data.support_response?.safety_notes);
  renderCases(data.similar_cases);

  retrievalWarning.textContent = data.retrieval_warning || "";
  retrievalWarning.classList.toggle("hidden", !data.retrieval_warning);
  resultsSection.classList.remove("hidden");
}

async function analyzeMessage() {
  const message = messageInput.value.trim();
  clearError();

  if (!message) {
    showError("Please enter a customer message before analyzing.");
    return;
  }

  setLoading(true);
  try {
    const response = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "The backend could not analyze this message.");
    }
    renderResults(data);
  } catch (error) {
    showError(error.message || "Something went wrong while analyzing the message.");
  } finally {
    setLoading(false);
  }
}

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.example;
    messageInput.focus();
  });
});

analyzeButton.addEventListener("click", analyzeMessage);
messageInput.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    analyzeMessage();
  }
});
