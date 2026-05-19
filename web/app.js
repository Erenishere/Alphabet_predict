const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const audioBtn = document.getElementById("audioBtn");
const statusText = document.getElementById("statusText");
const pointsText = document.getElementById("pointsText");
const predictionLetter = document.getElementById("predictionLetter");
const predictionConfidence = document.getElementById("predictionConfidence");
const predictionMessage = document.getElementById("predictionMessage");
const highestConfidenceLetter = document.getElementById("highestConfidenceLetter");
const recentLetter = document.getElementById("recentLetter");
const recentLetters = document.getElementById("recentLetters");
const previewImage = document.getElementById("previewImage");
const modelStatus = document.getElementById("modelStatus");
const latencyMetric = document.getElementById("latencyMetric");
const qualityMetric = document.getElementById("qualityMetric");

let drawing = false;
let strokes = [];
let activeStroke = null;
let requestInFlight = false;
let audioEnabled = true;
let voiceSupported = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
let predictionHistory = [];

function resizeCanvasForDevicePixelRatio() {
  const ratio = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || 900;
  const cssHeight = cssWidth * (520 / 900);
  canvas.width = Math.round(cssWidth * ratio);
  canvas.height = Math.round(cssHeight * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 10;
  redrawCanvas();
}

function redrawCanvas() {
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, canvas.clientWidth, canvas.clientHeight);

  strokes.forEach((stroke) => {
    if (!stroke || stroke.length < 2) {
      return;
    }

    ctx.beginPath();
    ctx.moveTo(stroke[0].x, stroke[0].y);
    for (let i = 1; i < stroke.length; i += 1) {
      ctx.lineTo(stroke[i].x, stroke[i].y);
    }
    ctx.stroke();
  });
}

function getCanvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: event.clientX - rect.left,
    y: event.clientY - rect.top,
    t: Date.now(),
  };
}

function startStroke(event) {
  drawing = true;
  activeStroke = [];
  strokes.push(activeStroke);
  canvas.setPointerCapture?.(event.pointerId);
  addPoint(getCanvasPoint(event));
}

function addPoint(point) {
  if (!activeStroke) {
    return;
  }

  const previousPoint = activeStroke[activeStroke.length - 1];
  if (previousPoint) {
    const dx = point.x - previousPoint.x;
    const dy = point.y - previousPoint.y;
    const distance = Math.sqrt((dx * dx) + (dy * dy));
    if (distance < 2.5) {
      return;
    }
  }

  activeStroke.push(point);
  pointsText.textContent = `${getTotalPointCount()} points in ${strokes.length} stroke${strokes.length === 1 ? "" : "s"}`;
  redrawCanvas();
}

function moveStroke(event) {
  if (!drawing) {
    return;
  }
  event.preventDefault();
  addPoint(getCanvasPoint(event));
}

function endStroke() {
  if (!drawing) {
    return;
  }

  drawing = false;
  if (activeStroke && activeStroke.length < 2) {
    strokes = strokes.filter((stroke) => stroke !== activeStroke);
  }
  activeStroke = null;

  statusText.textContent = getTotalPointCount() >= 5
    ? "Ready to predict."
    : "Keep drawing to build the letter.";
}

function getTotalPointCount() {
  return strokes.reduce((total, stroke) => total + stroke.length, 0);
}

async function fetchModelStatus() {
  try {
    const response = await fetch("/api/models");
    const data = await response.json();
    const allReady = data.models.alphabet && data.models.quality && data.models.stroke;
    modelStatus.textContent = allReady ? "Ready" : "Partial";
  } catch (error) {
    modelStatus.textContent = "Offline";
  }
}

function setLoadingState(isLoading) {
  requestInFlight = isLoading;
  predictBtn.disabled = isLoading;
  clearBtn.disabled = isLoading;
  if (isLoading) {
    statusText.textContent = "Predicting...";
  }
}

function resetResults() {
  predictionLetter.textContent = "?";
  predictionConfidence.textContent = "Confidence --";
  predictionMessage.textContent = "Draw a letter to start.";
  highestConfidenceLetter.textContent = "--";
  previewImage.removeAttribute("src");
  latencyMetric.textContent = "-- ms";
  qualityMetric.textContent = "--";
}

function normalizeConfidencePercent(candidate) {
  if (!candidate) {
    return null;
  }

  if (Number.isFinite(candidate.confidence_percent)) {
    return Number(candidate.confidence_percent);
  }

  if (Number.isFinite(candidate.confidence)) {
    return Number(candidate.confidence) * 100;
  }

  return null;
}

function formatCandidate(candidate) {
  const percent = normalizeConfidencePercent(candidate);
  if (!candidate?.letter || percent === null) {
    return "--";
  }

  return `${candidate.letter} (${percent.toFixed(1)}%)`;
}

function getHighestConfidenceCandidate(result) {
  const candidates = Array.isArray(result.top_candidates) ? result.top_candidates : [];
  const availableCandidates = candidates.filter((candidate) => candidate?.letter);

  if (!availableCandidates.length) {
    return result.prediction || null;
  }

  return availableCandidates.reduce((highest, candidate) => {
    const highestPercent = normalizeConfidencePercent(highest) ?? -1;
    const candidatePercent = normalizeConfidencePercent(candidate) ?? -1;
    return candidatePercent > highestPercent ? candidate : highest;
  }, availableCandidates[0]);
}

function updatePredictionHistory(prediction) {
  if (!prediction?.letter) {
    return;
  }

  predictionHistory = [
    {
      letter: prediction.letter,
      confidencePercent: normalizeConfidencePercent(prediction),
    },
    ...predictionHistory,
  ].slice(0, 5);

  const latest = predictionHistory[0];
  recentLetter.textContent = latest.confidencePercent === null
    ? latest.letter
    : `${latest.letter} (${latest.confidencePercent.toFixed(1)}%)`;
  recentLetters.textContent = predictionHistory
    .map((item) => item.letter)
    .join(", ");
}

function getPredictionSpeechText(result) {
  if (!result.accepted || !result.prediction) {
    return result.message || "Please draw a clearer letter.";
  }

  const confidence = Number(result.prediction.confidence ?? 0);
  const letter = result.prediction.letter;
  if (confidence >= 0.85) {
    return `That's letter ${letter}.`;
  }
  if (confidence >= 0.6) {
    return `I think that's letter ${letter}.`;
  }
  return `Maybe letter ${letter}. Try drawing clearer.`;
}

function speak(text) {
  if (!audioEnabled || !voiceSupported || !text) {
    return;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.95;
  utterance.volume = 1;
  window.speechSynthesis.speak(utterance);
}

async function predict() {
  const totalPoints = getTotalPointCount();
  if (requestInFlight || totalPoints < 5) {
    if (totalPoints < 5) {
      statusText.textContent = "Draw a longer letter before predicting.";
    }
    return;
  }

  setLoadingState(true);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ strokes }),
    });

    const result = await response.json();

    statusText.textContent = result.message;
    predictionMessage.textContent = result.message;
    latencyMetric.textContent = `${result.latency_ms} ms`;
    qualityMetric.textContent = `${result.quality.score_percent}%`;

    const highestCandidate = getHighestConfidenceCandidate(result);
    highestConfidenceLetter.textContent = formatCandidate(highestCandidate);

    if (result.prediction) {
      predictionLetter.textContent = result.prediction.letter;
      predictionConfidence.textContent = `Confidence ${result.prediction.confidence_percent}%`;
      if (result.accepted) {
        updatePredictionHistory(result.prediction);
      }
    } else {
      predictionLetter.textContent = "?";
      predictionConfidence.textContent = "Confidence --";
    }

    if (result.preview_image) {
      previewImage.src = result.preview_image;
    } else {
      previewImage.removeAttribute("src");
    }

    speak(getPredictionSpeechText(result));
  } catch (error) {
    statusText.textContent = "Prediction failed. Check that the API server is running.";
    predictionMessage.textContent = "Prediction failed. Check that the API server is running.";
  } finally {
    setLoadingState(false);
  }
}

function clearCanvas() {
  strokes = [];
  activeStroke = null;
  statusText.textContent = "Waiting for input.";
  pointsText.textContent = "0 points in 0 strokes";
  redrawCanvas();
  resetResults();
}

async function fetchAudioStatus() {
  voiceSupported = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  if (!voiceSupported) {
    audioEnabled = false;
    updateAudioButton();
    return;
  }

  try {
    await fetch("/api/audio/disable", { method: "POST" });
  } catch (error) {
    // Browser speech is the primary voice path; server-side TTS is optional.
  }

  audioEnabled = localStorage.getItem("alphabetVoiceEnabled") !== "false";
  updateAudioButton();
}

async function toggleAudio() {
  if (!voiceSupported) {
    statusText.textContent = "Voice is not supported in this browser.";
    updateAudioButton();
    return;
  }

  audioEnabled = !audioEnabled;
  localStorage.setItem("alphabetVoiceEnabled", String(audioEnabled));
  updateAudioButton();

  if (audioEnabled) {
    speak("Voice feedback enabled.");
  } else {
    window.speechSynthesis.cancel();
  }
}

function updateAudioButton() {
  if (!voiceSupported) {
    audioBtn.textContent = "Voice Unavailable";
    audioBtn.disabled = true;
    audioBtn.classList.remove("active");
    return;
  }

  audioBtn.disabled = false;
  audioBtn.textContent = audioEnabled ? "Voice On" : "Voice Off";
  audioBtn.classList.toggle("active", audioEnabled);
}

canvas.addEventListener("pointerdown", startStroke);
canvas.addEventListener("pointermove", moveStroke);
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointerleave", endStroke);
canvas.addEventListener("pointercancel", endStroke);
audioBtn.addEventListener("click", toggleAudio);
clearBtn.addEventListener("click", clearCanvas);
predictBtn.addEventListener("click", predict);
window.addEventListener("resize", resizeCanvasForDevicePixelRatio);

resizeCanvasForDevicePixelRatio();
resetResults();
fetchModelStatus();
fetchAudioStatus();
