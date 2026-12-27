const state = {
  sourceType: "file",
  blob: null,
  sample: null,
  sessionId: null,
  objects: [],
  detectedObjects: [],
  result: null,
  stage: "annotated",
  unit: "cm",
  zoom: 1,
  fitWidth: 1,
  fitHeight: 1,
  panX: 0,
  panY: 0,
  dragging: false,
  dragStart: null,
  hoveredObjectId: null,
  selectedObjectId: null,
  cameraStream: null,
  overlapCycle: null,
  lastFileSignature: null,
  pendingWarnings: [],
  theme: "light",
  preset: "custom",
};

const els = {};
const $ = (selector) => document.querySelector(selector);

function toast(message) {
  if (!els.toast) {
    console.error(message);
    return;
  }
  els.toast.textContent = message;
  els.toast.classList.add("visible");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => els.toast.classList.remove("visible"), 2600);
}

function reportUiError(message, error = null) {
  const detail = error?.message ? `${message} ${error.message}` : message;
  console.error(detail, error || "");
  toast(message);
}

function applyTheme(theme = null, persist = false) {
  let selected = theme;
  if (!selected) {
    try {
      selected = window.localStorage.getItem("object-sm-theme");
    } catch (error) {
      console.warn("Impossible de lire le thème enregistré.", error);
    }
  }
  if (selected !== "light" && selected !== "dark") {
    selected = window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  state.theme = selected;
  document.documentElement.dataset.theme = selected;
  document.documentElement.style.colorScheme = selected;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", selected === "dark" ? "#151a18" : "#f3f4f0");
  if (persist) {
    try {
      window.localStorage.setItem("object-sm-theme", selected);
    } catch (error) {
      console.warn("Impossible d'enregistrer le thème choisi.", error);
    }
  }
  if (els.themeToggle) {
    const nextLabel = selected === "dark" ? "Light mode" : "Dark mode";
    els.themeToggle.textContent = `Switch to ${nextLabel.toLowerCase()}`;
    els.themeToggle.setAttribute("aria-pressed", String(selected === "dark"));
    els.themeToggle.setAttribute("aria-label", `Switch to ${nextLabel.toLowerCase()}`);
    els.themeToggle.title = `Switch to ${nextLabel.toLowerCase()}`;
  }
}

function updateRunState(message) {
  if (els.runState) els.runState.textContent = message;
}

function updateMeasureHint(ready = Boolean(state.blob || state.sample)) {
  if (!els.measureHint) return;
  els.measureHint.textContent = ready
    ? "La première exécution détecte les objets. Choisissez la référence, puis relancez la mesure."
    : "Chargez une image ou un exemple pour activer la mesure.";
}

function updateCalibrationSummary() {
  if (!els.calibrationSummary || !els.referenceWidth) return;
  const width = Number(els.referenceWidth.value);
  const height = Number(els.referenceHeight?.value);
  const hasWidth = Number.isFinite(width) && width > 0;
  const hasHeight = Number.isFinite(height) && height > 0;
  const selected = els.referenceIndex?.value === "" ? null : state.detectedObjects[Number(els.referenceIndex.value)];
  if (!hasWidth) {
    els.calibrationSummary.textContent = "Saisissez la largeur réelle et choisissez une boîte détectée.";
  } else if (!hasHeight) {
    els.calibrationSummary.textContent = "Largeur saisie · ajoutez la hauteur pour une référence rectangulaire.";
  } else {
    els.calibrationSummary.textContent = "L'échelle utilise la largeur et la hauteur de référence.";
  }
  if (selected && hasWidth) {
    const [pixelWidth, pixelHeight] = selected.size || [];
    const observed = Math.max(pixelWidth, pixelHeight) / Math.min(pixelWidth, pixelHeight);
    const expected = hasHeight ? Math.max(width, height) / Math.min(width, height) : 1;
    const mismatch = hasHeight ? Math.abs(observed / expected - 1) > 0.2 : observed > 1.15;
    if (mismatch) {
      els.calibrationSummary.textContent = hasHeight
        ? `Aspect incompatible · boîte ${observed.toFixed(2)}:1, dimensions ${expected.toFixed(2)}:1 · vérifiez la boîte ou le preset.`
        : `La boîte choisie a un aspect de ${observed.toFixed(2)}:1 · saisissez sa hauteur ou choisissez une référence carrée.`;
      els.calibrationSummary.classList.add("invalid");
      return false;
    }
  }
  els.calibrationSummary.classList.remove("invalid");
  return true;
}

function applyReferencePreset(value) {
  state.preset = value;
  const presets = {
    "bank-card": [8.56, 5.398],
    "coin-1-eur": [2.325, 2.325],
    "coin-2-eur": [2.575, 2.575],
    "coin-50-cent": [2.425, 2.425],
    "aruco-5": [5, 5],
  };
  const dimensions = presets[value];
  const locked = Boolean(dimensions);
  els.referenceWidth.readOnly = locked;
  els.referenceHeight.readOnly = locked;
  els.referenceWidth.value = dimensions ? String(dimensions[0]) : "";
  els.referenceHeight.value = dimensions ? String(dimensions[1]) : "";
  if (els.referenceGuidance) {
    els.referenceGuidance.textContent = value === "custom"
      ? "Mesurez la référence à la règle et saisissez ses dimensions réelles en cm."
      : "Utilisez ce preset uniquement pour la référence correspondante, placée dans le même plan que les objets.";
  }
  updateGroundTruthState();
}

function clearRunState() {
  state.sessionId = null;
  state.objects = [];
  state.detectedObjects = [];
  state.result = null;
  state.selectedObjectId = null;
  state.hoveredObjectId = null;
  state.overlapCycle = null;
  els.previewImage?.removeAttribute("src");
  els.canvasContent?.classList.add("hidden");
  els.canvasEmpty?.classList.remove("hidden");
  els.overlay?.replaceChildren();
  if (els.measurementsBody) {
    els.measurementsBody.innerHTML = '<tr><td colspan="3" class="empty-row">No measurements</td></tr>';
  }
  if (els.scaleReadout) els.scaleReadout.textContent = "— px/cm";
  if (els.scaleValue) els.scaleValue.textContent = "—";
  if (els.objectCount) els.objectCount.textContent = "—";
  if (els.canvasState) els.canvasState.textContent = "Pas d'analyse";
  updateRunState("En attente d'analyse");
  if (els.referenceIndex) {
    els.referenceIndex.disabled = true;
    els.referenceIndex.innerHTML = '<option value="">Choose reference box</option>';
  }
  if (els.downloadImageBtn) els.downloadImageBtn.disabled = true;
  if (els.exportJsonBtn) els.exportJsonBtn.disabled = true;
  if (els.exportCsvBtn) els.exportCsvBtn.disabled = true;
  updatePipeline();
}

function setSourceStatus(message, ready = false) {
  if (!els.sourceStatus) return;
  els.sourceStatus.textContent = message;
  els.sourceStatus.classList.toggle("ready", ready);
}

function setImageReady(ready) {
  if (!els.measureBtn) return;
  els.measureBtn.disabled = !ready;
  updateMeasureHint(ready);
  updateGroundTruthState();
  if (ready) setSourceStatus(state.sourceType === "camera" ? "Image capturée" : "Image chargée", true);
}

function updateGroundTruthState() {
  if (!els.referenceWidth) return;
  const hasGroundTruth = Number.isFinite(Number(els.referenceWidth.value)) && Number(els.referenceWidth.value) > 0;
  if (els.groundTruthState) {
    els.groundTruthState.textContent = hasGroundTruth ? "Dimensions réelles saisies" : "Dimensions réelles requises pour l'échelle";
    els.groundTruthState.parentElement?.classList.toggle("ready", hasGroundTruth);
  }
  updateCalibrationSummary();
}

function renderWarnings(warnings = [], fallback = "Aucune alerte pour le moment.") {
  const messages = [...state.pendingWarnings, ...warnings];
  if (els.warningList) {
    els.warningList.innerHTML = "";
    if (!messages.length) {
      const item = document.createElement("p");
      item.className = "state-message neutral";
      item.textContent = fallback;
      els.warningList.appendChild(item);
    } else {
      messages.forEach((warning) => {
        const item = document.createElement("p");
        item.className = "warning";
        item.textContent = warning;
        els.warningList.appendChild(item);
      });
    }
  }
  if (els.confidenceState) {
    els.confidenceState.textContent = messages.length ? "À vérifier" : "Aucune alerte";
    els.confidenceState.classList.toggle("ready", !messages.length);
  }
}

function updatePipeline(stage = null, complete = false) {
  const order = ["preprocess", "detect", "scale", "measure"];
  document.querySelectorAll(".pipeline-step").forEach((step) => {
    const index = order.indexOf(step.dataset.pipeline);
    if (complete) {
      step.classList.add("complete");
      return;
    }
    step.classList.toggle("complete", Boolean(stage && index < order.indexOf(stage)));
    step.classList.toggle("active", step.dataset.pipeline === stage);
  });
}

function cacheElements() {
  [
    "sourceStatus", "fileInput", "phoneInput", "sampleSelect", "dropZone", "cameraPreview",
    "cameraSelect", "startCameraBtn", "captureBtn", "cameraStatus", "referenceWidth",
    "referenceHeight", "minSize", "minArea", "referenceIndex", "referenceWidthError",
    "measureBtn", "canvasViewport", "canvasEmpty", "canvasContent", "previewImage", "overlay",
    "zoomOut", "zoomIn", "zoomReset", "zoomReadout", "warningList", "measurementsBody",
    "downloadImageBtn", "exportJsonBtn", "exportCsvBtn", "scaleReadout", "scaleValue", "objectCount",
    "loadSampleBtn", "themeToggle", "resetBtn", "toast", "groundTruthState", "calibrationSummary", "referenceGuidance", "referencePreset", "measureHint", "confidenceState", "stageReadout", "canvasState", "runState"
  ].forEach((id) => { els[id] = document.getElementById(id); });
}

function activateSource(source) {
  state.sourceType = source;
  document.querySelectorAll(".source-tab").forEach((tab) => {
    const active = tab.dataset.source === source;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".source-view").forEach((view) => {
    view.classList.toggle("active", view.dataset.view === source);
  });
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) throw new Error(`Le chargement de la liste d'exemples a échoué (${response.status}).`);
    const data = await response.json();
    els.sampleSelect.innerHTML = '<option value="">Choose sample image</option>' + data.samples
      .map((item) => `<option value="${item.name}">${item.name}</option>`).join("");
  } catch (error) {
    reportUiError("Impossible de charger la liste des exemples.", error);
  }
}

function clearImage() {
  state.blob = null;
  state.sample = null;
  state.lastFileSignature = null;
  state.pendingWarnings = [];
  clearRunState();
  renderWarnings([], "Aucune exécution. Les alertes de détection apparaîtront ici.");
  setImageReady(false);
  setSourceStatus("En attente d'une image");
  els.canvasEmpty?.querySelector("h2") && (els.canvasEmpty.querySelector("h2").textContent = "Chargez une image pour commencer");
  els.canvasEmpty?.querySelector("p") && (els.canvasEmpty.querySelector("p").textContent = "Choisissez un fichier, un exemple ou capturez une image.");
  updateRunState("En attente d'une entrée");
  updateGroundTruthState();
  updatePipeline();
}

function resetAll() {
  stopCamera();
  clearImage();
  els.fileInput.value = "";
  els.phoneInput.value = "";
  els.sampleSelect.value = "";
  els.referenceWidth.value = "";
  els.referenceHeight.value = "";
  els.minSize.value = "0.5";
  els.minArea.value = "100";
  els.referenceWidthError.textContent = "";
  els.referenceWidth.classList.remove("invalid");
  updateGroundTruthState();
  toast("L'interface a été réinitialisée.");
}

function chooseFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    toast("Choisissez un fichier image lisible.");
    return;
  }
  const signature = `${file.name}:${file.size}:${file.lastModified}`;
  state.pendingWarnings = signature === state.lastFileSignature
    ? ["Ce fichier a déjà été sélectionné. Vérifiez qu'il s'agit bien de l'image voulue avant de relancer l'analyse."]
    : [];
  state.lastFileSignature = signature;
  state.blob = file;
  state.sample = null;
  clearRunState();
  setImageReady(true);
  els.sampleSelect.value = "";
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Image chargée";
  els.canvasEmpty.querySelector("p").textContent = `${file.name} — saisissez la largeur de référence, puis lancez la mesure.`;
  updateRunState("Image chargée");
  renderWarnings([], state.pendingWarnings.length ? "Fichier dupliqué. Vérifiez l'image avant de relancer." : "Aucune exécution. Les alertes de détection apparaîtront ici.");
}

async function chooseSample(name) {
  if (!name) return;
  state.sample = name;
  state.blob = null;
  state.pendingWarnings = [];
  clearRunState();
  setImageReady(true);
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Exemple chargé";
  els.canvasEmpty.querySelector("p").textContent = `${name} — saisissez la largeur de référence, puis lancez la mesure.`;
  updateRunState("Exemple chargé");
  renderWarnings([], "Aucune exécution. Les alertes de détection apparaîtront ici.");
}

async function startCamera() {
  if (!window.isSecureContext && !["localhost", "127.0.0.1"].includes(window.location.hostname)) {
    const message = "L'accès caméra nécessite HTTPS ou localhost. Utilisez l'import de fichier ou de téléphone.";
    els.cameraStatus.textContent = message;
    reportUiError(message);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    const message = "L'accès caméra est indisponible dans ce navigateur. Utilisez l'import de fichier ou de téléphone.";
    els.cameraStatus.textContent = message;
    reportUiError(message);
    return;
  }
  stopCamera();
  try {
    const selectedDevice = els.cameraSelect.value;
    const video = { width: { ideal: 1280 }, height: { ideal: 720 } };
    if (selectedDevice) video.deviceId = { exact: selectedDevice };
    try {
      state.cameraStream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    } catch (error) {
      if (!selectedDevice || error.name !== "OverconstrainedError") throw error;
      els.cameraStatus.textContent = "La caméra choisie est indisponible. Essai de la caméra par défaut.";
      state.cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    els.cameraPreview.srcObject = state.cameraStream;
    await els.cameraPreview.play();
    els.captureBtn.disabled = false;
    els.cameraStatus.textContent = "Caméra active. Placez la référence et les objets dans le même plan.";
    await enumerateCameras();
  } catch (error) {
    els.captureBtn.disabled = true;
    const reason = error.name === "NotAllowedError"
      ? "L'accès caméra a été refusé. Autorisez la caméra ou importez un fichier."
      : error.name === "NotFoundError"
        ? "Aucune caméra détectée. Utilisez l'import de fichier ou de téléphone."
        : `Impossible de démarrer la caméra (${error.name || "erreur inconnue"}). Utilisez l'import de fichier ou de téléphone.`;
    els.cameraStatus.textContent = reason;
    reportUiError(reason, error);
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
  }
  state.cameraStream = null;
  if (els.cameraPreview) els.cameraPreview.srcObject = null;
  if (els.captureBtn) els.captureBtn.disabled = true;
}

async function enumerateCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((device) => device.kind === "videoinput");
    els.cameraSelect.innerHTML = cameras.map((camera, index) => `<option value="${camera.deviceId}">${camera.label || `Caméra ${index + 1}`}</option>`).join("");
  } catch (error) {
    els.cameraStatus.textContent = "Liste des caméras indisponible. Vous pouvez essayer la caméra par défaut.";
    console.warn("Impossible de lister les caméras.", error);
  }
}

function captureFrame() {
  const video = els.cameraPreview;
  if (!video.videoWidth) {
    toast("Attendez le démarrage de l'aperçu caméra.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      reportUiError("Impossible de capturer l'image de la caméra.");
      return;
    }
    state.blob = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
    state.sample = null;
    state.pendingWarnings = [];
    clearRunState();
    setImageReady(true);
    els.canvasEmpty.classList.remove("hidden");
    els.canvasEmpty.querySelector("h2").textContent = "Image capturée";
    els.canvasEmpty.querySelector("p").textContent = "Saisissez la largeur de référence, puis lancez la mesure.";
    updateRunState("Image capturée");
    renderWarnings([], "Image capturée. Aucune exécution.");
    toast("Image capturée. Saisissez les dimensions réelles, puis lancez la mesure.");
  }, "image/jpeg", 0.92);
}

function validateCalibration() {
  const width = Number(els.referenceWidth.value);
  els.referenceWidthError.textContent = "";
  els.referenceWidth.classList.remove("invalid");
  updateGroundTruthState();
  if (!Number.isFinite(width) || width <= 0) {
    els.referenceWidthError.textContent = "Saisissez la largeur réelle de référence en cm.";
    els.referenceWidth.classList.add("invalid");
    return false;
  }
  if (els.referenceHeight.value !== "" && (!Number.isFinite(Number(els.referenceHeight.value)) || Number(els.referenceHeight.value) <= 0)) {
    els.referenceHeight.classList.add("invalid");
    toast("La hauteur réelle doit être supérieure à 0 cm.");
    return false;
  }
  if (els.referenceIndex.value !== "" && updateCalibrationSummary() === false) {
    toast("Vérifiez la boîte de référence et ses dimensions réelles avant la mesure.");
    return false;
  }
  for (const id of ["referenceHeight", "minSize", "minArea"]) {
    const input = document.getElementById(id);
    if (input.value !== "" && (!Number.isFinite(Number(input.value)) || (id !== "minArea" ? Number(input.value) <= 0 : Number(input.value) < 0))) {
      input.classList.add("invalid");
      toast(`Vérifiez le champ ${input.previousElementSibling?.textContent || "de calibration"}.`);
      return false;
    }
    input.classList.remove("invalid");
  }
  return true;
}

async function runMeasurement() {
  if (!state.blob && !state.sample) {
    toast("Chargez une image avant de lancer la mesure.");
    return;
  }
  if (!validateCalibration()) return;

  const form = new FormData();
  form.set("reference_width_cm", els.referenceWidth.value);
  if (els.referenceHeight.value) form.set("reference_height_cm", els.referenceHeight.value);
  if (els.minSize.value) form.set("min_size_cm", els.minSize.value);
  if (els.minArea.value !== "") form.set("min_area", els.minArea.value);
  if (els.referenceIndex.value !== "") form.set("reference_index", els.referenceIndex.value);
  if (state.sample) form.set("sample", state.sample);
  if (state.blob) form.set("image", state.blob);

  els.measureBtn.disabled = true;
  els.measureBtn.textContent = "Mesure en cours…";
  updateRunState("En cours");
  if (els.canvasState) els.canvasState.textContent = "En cours";
  try {
    const response = await fetch("/api/measure", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `La mesure a échoué (${response.status}).`);
    renderResult(data);
  } catch (error) {
    const message = error instanceof TypeError
      ? "Impossible de joindre le serveur local."
      : error instanceof SyntaxError
        ? "La réponse du serveur est illisible."
        : error.message;
    renderWarnings([message], "L'exécution a échoué.");
    if (els.canvasState) els.canvasState.textContent = "Échec";
    updateRunState("Échec");
    reportUiError("Échec de la mesure.", error);
  } finally {
    els.measureBtn.disabled = false;
    els.measureBtn.textContent = "Measure objects";
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[character]);
}

function renderResult(data) {
  state.sessionId = data.session_id;
  state.objects = data.objects || [];
  state.detectedObjects = data.detected_objects || [];
  state.result = data;
  state.selectedObjectId = null;
  state.overlapCycle = null;
  els.scaleReadout.textContent = data.pixels_per_cm == null ? "— px/cm" : `${data.pixels_per_cm.toFixed(2)} px/cm`;
  if (els.scaleValue) els.scaleValue.textContent = data.pixels_per_cm == null ? "—" : data.pixels_per_cm.toFixed(2);
  els.objectCount.textContent = String(data.detected_count ?? state.objects.length);
  const referenceRequired = Boolean(data.reference_required);
  if (els.downloadImageBtn) els.downloadImageBtn.disabled = referenceRequired || !data.previews?.annotated;
  if (els.exportJsonBtn) els.exportJsonBtn.disabled = referenceRequired;
  if (els.exportCsvBtn) els.exportCsvBtn.disabled = referenceRequired;
  renderWarnings(
    data.warnings || [],
    data.objects.length ? "Aucune alerte." : "Aucune mesure calculée."
  );

  els.referenceIndex.disabled = state.detectedObjects.length === 0;
  const rankedCandidates = new Map((data.reference_candidates || []).map((candidate, rank) => [candidate.index, { ...candidate, rank }]));
  const candidateOrder = state.detectedObjects.map((candidate, index) => ({ candidate, index }));
  candidateOrder.sort((a, b) => (rankedCandidates.get(b.index)?.score ?? -1) - (rankedCandidates.get(a.index)?.score ?? -1));
  els.referenceIndex.innerHTML = '<option value="">Choose reference box</option>' + candidateOrder
    .map(({ candidate, index }) => {
      const [width, height] = candidate.size || [];
      const dimensions = Number.isFinite(Number(width)) && Number.isFinite(Number(height))
        ? ` · ${Number(width).toFixed(1)} × ${Number(height).toFixed(1)} px`
        : "";
      const recommendation = rankedCandidates.get(index);
      const fit = recommendation
        ? recommendation.eligible ? " · aspect proche" : " · aspect à vérifier"
        : "";
      return `<option value="${index}"${Number(data.reference_index) === index ? " selected" : ""}>Object ${index + 1}${dimensions}${fit}</option>`;
    }).join("");
  updateGroundTruthState();

  if (referenceRequired) {
    if (els.canvasState) els.canvasState.textContent = "Référence à choisir";
    updateRunState("Choisir la référence");
    updatePipeline("detect", false);
    state.stage = "annotated";
    selectStage("annotated");
    updatePipeline("detect", false);
    renderTable();
    toast("Choisissez la boîte de référence, puis relancez la mesure.");
    return;
  }

  if (els.canvasState) els.canvasState.textContent = data.objects.length ? "Terminé" : "Aucun objet cible";
  updateRunState(data.objects.length ? "Terminé" : "Aucun objet cible");
  updatePipeline(null, true);
  renderTable();
  selectStage(state.stage);
  toast(data.objects.length ? `${data.objects.length} objet(s) mesuré(s).` : "Analyse terminée sans objet cible.");
}

function renderTable() {
  if (!state.objects.length) {
    els.measurementsBody.innerHTML = '<tr><td colspan="3" class="empty-row">No measurements</td></tr>';
    return;
  }
  els.measurementsBody.innerHTML = "";
  state.objects.forEach((object) => {
    const row = document.createElement("tr");
    row.dataset.objectId = object.index;
    row.className = object.is_reference ? "reference" : "target";
    const length = state.unit === "cm" ? `${object.length_cm.toFixed(2)} cm` : `${object.length_mm.toFixed(1)} mm`;
    const width = state.unit === "cm" ? `${object.width_cm.toFixed(2)} cm` : `${object.width_mm.toFixed(1)} mm`;

    const labelCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "object-badge";
    badge.textContent = object.is_reference ? "REF" : `#${object.index + 1}`;
    labelCell.appendChild(badge);

    const lengthCell = document.createElement("td");
    lengthCell.textContent = length;
    const widthCell = document.createElement("td");
    widthCell.textContent = width;

    row.append(labelCell, lengthCell, widthCell);
    row.addEventListener("mouseenter", () => highlightObject(object.index, false));
    row.addEventListener("mouseleave", () => clearHighlight(object.index));
    row.addEventListener("click", () => selectObject(object.index));
    els.measurementsBody.appendChild(row);
  });
  applySelection();
}

function highlightObject(id, selected) {
  state.hoveredObjectId = id;
  els.measurementsBody.querySelectorAll("tr").forEach((row) => row.classList.toggle("selected", selected && Number(row.dataset.objectId) === id));
  els.overlay.querySelectorAll("polygon").forEach((polygon) => {
    polygon.style.opacity = Number(polygon.dataset.objectId) === id ? "1" : "0.72";
  });
}

function clearHighlight(id) {
  if (state.hoveredObjectId === id) state.hoveredObjectId = null;
  if (state.selectedObjectId == null) {
    els.overlay.querySelectorAll("polygon").forEach((polygon) => { polygon.style.opacity = "1"; });
  }
  applySelection();
}

function selectObject(id) {
  state.selectedObjectId = id;
  applySelection();
  const row = els.measurementsBody.querySelector(`tr[data-object-id="${id}"]`);
  row?.scrollIntoView({ block: "nearest" });
}

function applySelection() {
  els.measurementsBody.querySelectorAll("tr").forEach((row) => {
    row.classList.toggle("selected", Number(row.dataset.objectId) === state.selectedObjectId);
  });
  els.overlay.querySelectorAll("polygon").forEach((polygon) => {
    const selected = Number(polygon.dataset.objectId) === state.selectedObjectId;
    polygon.classList.toggle("selected", selected);
  });
}

async function selectStage(stage) {
  state.stage = stage;
  const stageLabels = {
    annotated: state.result?.reference_required ? "Étape 02 / boîtes candidates" : "Étape 04 / mesures annotées",
    edges: "Étape 01 / carte de contours",
    original: "Source / image originale",
  };
  if (els.stageReadout) els.stageReadout.textContent = stageLabels[stage] || stage;
  if (els.canvasState) els.canvasState.textContent = state.sessionId ? stageLabels[stage] : "Pas d'analyse";
  updatePipeline(stage === "annotated" ? "measure" : stage === "edges" ? "preprocess" : null);
  document.querySelectorAll(".segmented button").forEach((button) => {
    const active = button.dataset.stage === stage;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  if (!state.sessionId) return;

  els.overlay?.replaceChildren();
  els.previewImage.onerror = () => toast("Impossible de charger cet aperçu.");
  els.previewImage.src = `/api/preview/${state.sessionId}/${stage}`;
  els.previewImage.onload = () => {
    const naturalWidth = els.previewImage.naturalWidth;
    const naturalHeight = els.previewImage.naturalHeight;
    state.naturalWidth = naturalWidth;
    state.naturalHeight = naturalHeight;
    fitPreview();
    if (stage === "annotated") drawOverlay();
  };
  els.canvasEmpty.classList.add("hidden");
  els.canvasContent.classList.remove("hidden");
}

function fitPreview() {
  if (!state.naturalWidth || !state.naturalHeight) return;
  const viewport = els.canvasViewport.getBoundingClientRect();
  const availableWidth = viewport.width - 24;
  const availableHeight = viewport.height - 24;
  state.fitWidth = Math.min(availableWidth / state.naturalWidth, availableHeight / state.naturalHeight);
  state.fitHeight = state.fitWidth;
  applyCanvasTransform();
}

function applyCanvasTransform() {
  if (!state.naturalWidth) return;
  const width = state.naturalWidth * state.fitWidth * state.zoom;
  const height = state.naturalHeight * state.fitHeight * state.zoom;
  els.canvasContent.style.width = `${width}px`;
  els.canvasContent.style.height = `${height}px`;
  els.previewImage.style.width = `${width}px`;
  els.previewImage.style.height = `${height}px`;
  els.canvasContent.style.transform = `translate(-50%, -50%) translate(${state.panX}px, ${state.panY}px)`;
  els.overlay.setAttribute("viewBox", `0 0 ${state.naturalWidth} ${state.naturalHeight}`);
  els.zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
}

function drawOverlay() {
  if (!els.overlay) return;
  els.overlay.replaceChildren();
  state.objects.forEach((object) => {
    const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    polygon.dataset.objectId = object.index;
    polygon.setAttribute("points", object.rectangle_px.points.map((point) => point.join(",")).join(" "));
    polygon.setAttribute("fill", "none");
    polygon.setAttribute("stroke", object.is_reference ? "#BD4B32" : "#F3F4F0");
    polygon.setAttribute("stroke-width", "3");
    polygon.setAttribute("vector-effect", "non-scaling-stroke");
    polygon.style.cursor = "pointer";

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    const first = object.rectangle_px.points[0];
    label.setAttribute("x", String(first[0]));
    label.setAttribute("y", String(Math.max(first[1] - 8, 12)));
    label.setAttribute("fill", object.is_reference ? "#BD4B32" : "#F3F4F0");
    label.setAttribute("font-size", "16");
    label.setAttribute("font-weight", "500");
    label.textContent = object.is_reference ? `REF ${object.length_cm.toFixed(1)} × ${object.width_cm.toFixed(1)} cm` : `#${object.index + 1} ${object.length_cm.toFixed(1)} × ${object.width_cm.toFixed(1)} cm`;

    polygon.addEventListener("mouseenter", () => highlightObject(object.index, false));
    polygon.addEventListener("mouseleave", () => clearHighlight(object.index));
    polygon.addEventListener("click", (event) => {
      event.stopPropagation();
      selectObject(object.index);
    });
    els.overlay.append(polygon, label);
  });
  applySelection();
}

function pointInsidePolygon(point, polygon) {
  let inside = false;
  const points = [...polygon.getAttribute("points").trim().split(/\s+/)].map((pair) => pair.split(",").map(Number));
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const xi = points[i][0], yi = points[i][1];
    const xj = points[j][0], yj = points[j][1];
    const intersect = ((yi > point.y) !== (yj > point.y)) && (point.x < (xj - xi) * (point.y - yi) / (yj - yi || 1) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function polygonArea(polygon) {
  const points = [...polygon.getAttribute("points").trim().split(/\s+/)].map((pair) => pair.split(",").map(Number));
  let area = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    area += points[j][0] * points[i][1] - points[i][0] * points[j][1];
  }
  return Math.abs(area / 2);
}

function handleOverlayClick(event) {
  if (!state.sessionId || state.stage !== "annotated") return;
  const rect = els.overlay.getBoundingClientRect();
  const point = {
    x: (event.clientX - rect.left) / rect.width * state.naturalWidth,
    y: (event.clientY - rect.top) / rect.height * state.naturalHeight,
  };
  const candidates = [...els.overlay.querySelectorAll("polygon")]
    .filter((polygon) => pointInsidePolygon(point, polygon))
    .sort((a, b) => polygonArea(a) - polygonArea(b));
  if (!candidates.length) return;

  const key = `${Math.round(point.x)}:${Math.round(point.y)}:${candidates.map((item) => item.dataset.objectId).join("-")}`;
  if (state.overlapCycle?.key !== key) state.overlapCycle = { key, step: 0 };
  const candidate = candidates[state.overlapCycle.step % candidates.length];
  state.overlapCycle.step += 1;
  selectObject(Number(candidate.dataset.objectId));
}

function setupInteractions() {
  document.querySelectorAll(".source-tab").forEach((tab) => tab.addEventListener("click", () => activateSource(tab.dataset.source)));
  els.fileInput.addEventListener("change", () => chooseFile(els.fileInput.files[0]));
  els.phoneInput.addEventListener("change", () => chooseFile(els.phoneInput.files[0]));
  els.sampleSelect.addEventListener("change", () => chooseSample(els.sampleSelect.value));
  els.loadSampleBtn?.addEventListener("click", () => {
    activateSource("file");
    els.sampleSelect.focus();
  });

  els.dropZone.addEventListener("dragover", (event) => { event.preventDefault(); els.dropZone.classList.add("dragging"); });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragging"));
  els.dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    els.dropZone.classList.remove("dragging");
    chooseFile(event.dataTransfer.files[0]);
  });

  els.startCameraBtn.addEventListener("click", startCamera);
  els.captureBtn.addEventListener("click", captureFrame);
  els.measureBtn.addEventListener("click", runMeasurement);
  els.resetBtn.addEventListener("click", resetAll);
  els.themeToggle?.addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark", true));
  els.overlay?.addEventListener("click", handleOverlayClick);

  document.querySelectorAll(".segmented button").forEach((button) => button.addEventListener("click", () => selectStage(button.dataset.stage)));
  document.querySelectorAll(".unit-toggle button").forEach((button) => button.addEventListener("click", () => {
    state.unit = button.dataset.unit;
    document.querySelectorAll(".unit-toggle button").forEach((item) => item.classList.toggle("active", item === button));
    renderTable();
  }));

  els.zoomIn.addEventListener("click", () => { state.zoom = Math.min(3, state.zoom + 0.25); applyCanvasTransform(); });
  els.zoomOut.addEventListener("click", () => { state.zoom = Math.max(0.5, state.zoom - 0.25); applyCanvasTransform(); });
  els.zoomReset.addEventListener("click", () => { state.zoom = 1; state.panX = 0; state.panY = 0; fitPreview(); });

  els.canvasViewport.addEventListener("pointerdown", (event) => {
    if (!state.sessionId || event.target.closest("polygon")) return;
    state.dragging = true;
    state.dragStart = { x: event.clientX - state.panX, y: event.clientY - state.panY };
    els.canvasViewport.setPointerCapture(event.pointerId);
  });
  els.canvasViewport.addEventListener("pointermove", (event) => {
    if (!state.dragging) return;
    state.panX = event.clientX - state.dragStart.x;
    state.panY = event.clientY - state.dragStart.y;
    applyCanvasTransform();
  });
  els.canvasViewport.addEventListener("pointerup", () => { state.dragging = false; });
  els.canvasViewport.addEventListener("pointercancel", () => { state.dragging = false; });
  els.canvasViewport.addEventListener("lostpointercapture", () => { state.dragging = false; });

  const exportSession = (kind, label) => {
    if (!state.sessionId) {
      toast(`Lancez l'analyse avant d'exporter ${label}.`);
      return;
    }
    window.location.assign(`/api/export/${kind}/${state.sessionId}`);
  };
  els.downloadImageBtn.addEventListener("click", () => exportSession("image", "an image"));
  els.exportJsonBtn?.addEventListener("click", () => exportSession("json", "JSON"));
  els.exportCsvBtn.addEventListener("click", () => exportSession("csv", "CSV"));

  window.addEventListener("beforeunload", stopCamera);
}

function boot() {
  cacheElements();
  applyTheme();
  els.referenceWidth?.addEventListener("input", updateGroundTruthState);
  els.referenceHeight?.addEventListener("input", updateGroundTruthState);
  els.referenceIndex?.addEventListener("change", updateGroundTruthState);
  els.referencePreset?.addEventListener("change", () => applyReferencePreset(els.referencePreset.value));
  updateGroundTruthState();
  renderWarnings([], "Aucune exécution. Les alertes de détection apparaîtront ici.");
  setupInteractions();
  loadSamples();
  enumerateCameras();
}

window.addEventListener("error", (event) => {
  if (event.error) reportUiError("Une erreur inattendue est survenue dans l'interface.", event.error);
});
window.addEventListener("unhandledrejection", (event) => {
  reportUiError("Une requête de l'interface a échoué.", event.reason instanceof Error ? event.reason : new Error(String(event.reason)));
});

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
