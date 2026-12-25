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
  toast(detail);
}

function applyTheme(theme = null, persist = false) {
  let selected = theme;
  if (!selected) {
    try {
      selected = window.localStorage.getItem("object-sm-theme");
    } catch (error) {
      console.warn("Theme preference could not be read.", error);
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
      console.warn("Theme preference could not be saved.", error);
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
    ? "Enter reference width, then measure objects"
    : "Load an image or sample to enable measurement";
}

function updateCalibrationSummary() {
  if (!els.calibrationSummary || !els.referenceWidth) return;
  const width = Number(els.referenceWidth.value);
  const height = Number(els.referenceHeight?.value);
  const hasWidth = Number.isFinite(width) && width > 0;
  const hasHeight = Number.isFinite(height) && height > 0;
  if (!hasWidth) {
    els.calibrationSummary.textContent = "Reference width required · height optional";
  } else if (!hasHeight) {
    els.calibrationSummary.textContent = "Scale uses width only · add height for a rectangular reference";
  } else {
    els.calibrationSummary.textContent = "Scale uses reference width and height";
  }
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
  if (els.canvasState) els.canvasState.textContent = "No run";
  updateRunState("Awaiting run");
  if (els.referenceIndex) {
    els.referenceIndex.disabled = true;
    els.referenceIndex.innerHTML = '<option value="">Leftmost detected box</option>';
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
  if (ready) setSourceStatus(state.sourceType === "camera" ? "Frame ready" : "Image ready", true);
}

function updateGroundTruthState() {
  if (!els.referenceWidth) return;
  const hasGroundTruth = Number.isFinite(Number(els.referenceWidth.value)) && Number(els.referenceWidth.value) > 0;
  if (els.groundTruthState) {
    els.groundTruthState.textContent = hasGroundTruth ? "Ground truth supplied" : "Ground truth required for scale";
    els.groundTruthState.parentElement?.classList.toggle("ready", hasGroundTruth);
  }
  updateCalibrationSummary();
}

function renderWarnings(warnings = [], fallback = "No run yet.") {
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
    els.confidenceState.textContent = messages.length ? "Review required" : "No warnings";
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
    "loadSampleBtn", "themeToggle", "resetBtn", "toast", "groundTruthState", "calibrationSummary", "measureHint", "confidenceState", "stageReadout", "canvasState", "runState"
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
    if (!response.ok) throw new Error(`Sample list request failed (${response.status}).`);
    const data = await response.json();
    els.sampleSelect.innerHTML = '<option value="">Choose sample image</option>' + data.samples
      .map((item) => `<option value="${item.name}">${item.name}</option>`).join("");
  } catch (error) {
    reportUiError("Could not load the sample list.", error);
  }
}

function clearImage() {
  state.blob = null;
  state.sample = null;
  state.lastFileSignature = null;
  state.pendingWarnings = [];
  clearRunState();
  renderWarnings([], "No run yet. Warnings and low-confidence detections will appear here.");
  setImageReady(false);
  setSourceStatus("Awaiting image");
  els.canvasEmpty?.querySelector("h2") && (els.canvasEmpty.querySelector("h2").textContent = "Load an image to begin");
  els.canvasEmpty?.querySelector("p") && (els.canvasEmpty.querySelector("p").textContent = "Choose a file, a bundled sample, or capture a frame.");
  updateRunState("Awaiting input");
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
  toast("Workbench cleared.");
}

function chooseFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    toast("Choose a readable image file.");
    return;
  }
  const signature = `${file.name}:${file.size}:${file.lastModified}`;
  state.pendingWarnings = signature === state.lastFileSignature
    ? ["Duplicate file selected. Confirm that this is the intended image before re-running the pipeline."]
    : [];
  state.lastFileSignature = signature;
  state.blob = file;
  state.sample = null;
  clearRunState();
  setImageReady(true);
  els.sampleSelect.value = "";
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Image ready";
  els.canvasEmpty.querySelector("p").textContent = `${file.name} — add reference width, then measure objects.`;
  updateRunState("Image loaded");
  renderWarnings([], state.pendingWarnings.length ? "Duplicate file selected. No new run yet." : "No run yet. Warnings and low-confidence detections will appear here.");
}

async function chooseSample(name) {
  if (!name) return;
  state.sample = name;
  state.blob = null;
  state.pendingWarnings = [];
  clearRunState();
  setImageReady(true);
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Sample loaded";
  els.canvasEmpty.querySelector("p").textContent = `${name} — add reference width, then measure objects.`;
  updateRunState("Sample loaded");
  renderWarnings([], "No run yet. Warnings and low-confidence detections will appear here.");
}

async function startCamera() {
  if (!window.isSecureContext && !["localhost", "127.0.0.1"].includes(window.location.hostname)) {
    const message = "Camera access requires HTTPS or localhost. Use file or phone input on this page.";
    els.cameraStatus.textContent = message;
    reportUiError(message);
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    const message = "Camera access is unavailable in this browser. Use file or phone input.";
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
      els.cameraStatus.textContent = "Selected camera is unavailable. Trying the default camera.";
      state.cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    els.cameraPreview.srcObject = state.cameraStream;
    await els.cameraPreview.play();
    els.captureBtn.disabled = false;
    els.cameraStatus.textContent = "Camera live. Position the reference and targets together.";
    await enumerateCameras();
  } catch (error) {
    els.captureBtn.disabled = true;
    const reason = error.name === "NotAllowedError"
      ? "Camera permission was denied. Allow camera access or use file input."
      : error.name === "NotFoundError"
        ? "No camera was found. Use file or phone input."
        : `Camera could not start (${error.name || "unknown error"}). Use file or phone input.`;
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
    els.cameraSelect.innerHTML = cameras.map((camera, index) => `<option value="${camera.deviceId}">${camera.label || `Camera ${index + 1}`}</option>`).join("");
  } catch (error) {
    els.cameraStatus.textContent = "Camera list unavailable. The default camera can still be tried.";
    console.warn("Camera enumeration failed.", error);
  }
}

function captureFrame() {
  const video = els.cameraPreview;
  if (!video.videoWidth) {
    toast("Wait for the camera preview to start.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) {
      reportUiError("The camera frame could not be captured.");
      return;
    }
    state.blob = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
    state.sample = null;
    state.pendingWarnings = [];
    clearRunState();
    setImageReady(true);
    els.canvasEmpty.classList.remove("hidden");
    els.canvasEmpty.querySelector("h2").textContent = "Frame ready";
    els.canvasEmpty.querySelector("p").textContent = "Add reference width, then measure objects.";
    updateRunState("Frame ready");
    renderWarnings([], "Frame captured. No run yet.");
    toast("Frame captured. Add ground truth, then measure objects.");
  }, "image/jpeg", 0.92);
}

function validateCalibration() {
  const width = Number(els.referenceWidth.value);
  els.referenceWidthError.textContent = "";
  els.referenceWidth.classList.remove("invalid");
  updateGroundTruthState();
  if (!Number.isFinite(width) || width <= 0) {
    els.referenceWidthError.textContent = "Enter a positive finite value.";
    els.referenceWidth.classList.add("invalid");
    return false;
  }
  for (const id of ["referenceHeight", "minSize", "minArea"]) {
    const input = document.getElementById(id);
    if (input.value !== "" && (!Number.isFinite(Number(input.value)) || (id !== "minArea" ? Number(input.value) <= 0 : Number(input.value) < 0))) {
      input.classList.add("invalid");
      toast(`Check ${input.previousElementSibling?.textContent || "calibration"}.`);
      return false;
    }
    input.classList.remove("invalid");
  }
  return true;
}

async function runMeasurement() {
  if (!state.blob && !state.sample) {
    toast("Load an image before measuring.");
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
  els.measureBtn.textContent = "Measuring…";
  updateRunState("Running");
  if (els.canvasState) els.canvasState.textContent = "Running";
  try {
    const response = await fetch("/api/measure", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Measurement failed (${response.status}).`);
    renderResult(data);
  } catch (error) {
    renderWarnings([error.message], "Pipeline failed.");
    if (els.canvasState) els.canvasState.textContent = "Run failed";
    updateRunState("Run failed");
    reportUiError("Measurement failed.", error);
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
  if (els.downloadImageBtn) els.downloadImageBtn.disabled = !data.previews?.annotated;
  if (els.exportJsonBtn) els.exportJsonBtn.disabled = false;
  if (els.exportCsvBtn) els.exportCsvBtn.disabled = false;
  renderWarnings(data.warnings || [], data.objects.length ? "No warnings." : "No objects were measured.");
  if (els.canvasState) els.canvasState.textContent = data.objects.length ? "Run complete" : "No target objects";
  updateRunState(data.objects.length ? "Run complete" : "No target objects");
  updatePipeline(null, true);

  els.referenceIndex.disabled = state.detectedObjects.length === 0;
  els.referenceIndex.innerHTML = '<option value="">Leftmost detected object</option>' + state.detectedObjects
    .map((_, index) => `<option value="${index}">Object ${index + 1}</option>`).join("");

  renderTable();
  selectStage(state.stage);
  toast(data.objects.length ? `${data.objects.length} object${data.objects.length === 1 ? "" : "s"} measured.` : "Measurement completed with no targets.");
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
    annotated: "Stage 04 / measured overlay",
    edges: "Stage 01 / edge map",
    original: "Source / original image",
  };
  if (els.stageReadout) els.stageReadout.textContent = stageLabels[stage] || stage;
  if (els.canvasState) els.canvasState.textContent = state.sessionId ? stageLabels[stage] : "No run";
  updatePipeline(stage === "annotated" ? "measure" : stage === "edges" ? "preprocess" : null);
  document.querySelectorAll(".segmented button").forEach((button) => {
    const active = button.dataset.stage === stage;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  if (!state.sessionId) return;

  els.overlay?.replaceChildren();
  els.previewImage.onerror = () => toast("Preview could not be loaded.");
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
      toast(`Run the pipeline before exporting ${label}.`);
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
  updateGroundTruthState();
  renderWarnings([], "No run yet. Warnings and low-confidence detections will appear here.");
  setupInteractions();
  loadSamples();
  enumerateCameras();
}

window.addEventListener("error", (event) => {
  if (event.error) reportUiError("The interface encountered an unexpected error.", event.error);
});
window.addEventListener("unhandledrejection", (event) => {
  reportUiError("An interface request failed.", event.reason instanceof Error ? event.reason : new Error(String(event.reason)));
});

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
