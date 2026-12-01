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
};

const els = {};
const $ = (selector) => document.querySelector(selector);

function toast(message) {
  els.toast.textContent = message;
  els.toast.classList.add("visible");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => els.toast.classList.remove("visible"), 2600);
}

function setSourceStatus(message, ready = false) {
  els.sourceStatus.textContent = message;
  els.sourceStatus.classList.toggle("ready", ready);
}

function setImageReady(ready) {
  els.measureBtn.disabled = !ready;
  if (ready) setSourceStatus(state.sourceType === "camera" ? "Frame ready" : "Image ready", true);
}

function cacheElements() {
  [
    "sourceStatus", "fileInput", "phoneInput", "sampleSelect", "dropZone", "cameraPreview",
    "cameraSelect", "startCameraBtn", "captureBtn", "cameraStatus", "referenceWidth",
    "referenceHeight", "minSize", "minArea", "referenceIndex", "referenceWidthError",
    "measureBtn", "canvasViewport", "canvasEmpty", "canvasContent", "previewImage", "overlay",
    "zoomOut", "zoomIn", "zoomReset", "zoomReadout", "warningList", "measurementsBody",
    "downloadImageBtn", "exportCsvBtn", "scaleReadout", "objectCount", "loadSampleBtn",
    "resetBtn", "toast"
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
    const data = await response.json();
    els.sampleSelect.innerHTML = '<option value="">Choose sample image</option>' + data.samples
      .map((item) => `<option value="${item.name}">${item.name}</option>`).join("");
  } catch (error) {
    toast("Could not load the sample list.");
  }
}

function clearImage() {
  state.blob = null;
  state.sample = null;
  state.sessionId = null;
  state.objects = [];
  state.detectedObjects = [];
  state.result = null;
  els.previewImage.removeAttribute("src");
  els.canvasContent.classList.add("hidden");
  els.canvasEmpty.classList.remove("hidden");
  els.overlay.replaceChildren();
  els.warningList.innerHTML = "<p>No run yet.</p>";
  els.measurementsBody.innerHTML = '<tr><td colspan="3" class="empty-row">No measurements</td></tr>';
  els.scaleReadout.textContent = "— px/cm";
  els.objectCount.textContent = "—";
  els.referenceIndex.disabled = true;
  els.referenceIndex.innerHTML = '<option value="">Leftmost detected object</option>';
  els.downloadImageBtn.disabled = true;
  els.exportCsvBtn.disabled = true;
  setImageReady(false);
  setSourceStatus("No image");
}

function resetAll() {
  stopCamera();
  clearImage();
  els.fileInput.value = "";
  els.phoneInput.value = "";
  els.sampleSelect.value = "";
  els.referenceWidth.value = "2.5";
  els.referenceHeight.value = "";
  els.minSize.value = "0.5";
  els.minArea.value = "100";
  els.referenceWidthError.textContent = "";
  els.referenceWidth.classList.remove("invalid");
  toast("Workbench cleared.");
}

function chooseFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    toast("Choose a readable image file.");
    return;
  }
  state.blob = file;
  state.sample = null;
  setImageReady(true);
  els.sampleSelect.value = "";
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Image ready";
  els.canvasEmpty.querySelector("p").textContent = "Adjust calibration, then measure objects.";
}

async function chooseSample(name) {
  if (!name) return;
  state.sample = name;
  state.blob = null;
  setImageReady(true);
  els.canvasEmpty.classList.remove("hidden");
  els.canvasEmpty.querySelector("h2").textContent = "Sample ready";
  els.canvasEmpty.querySelector("p").textContent = name;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    els.cameraStatus.textContent = "Camera access is unavailable in this browser.";
    toast("Camera unavailable. Use file or phone input.");
    return;
  }
  stopCamera();
  try {
    const constraints = { video: { width: { ideal: 1280 }, height: { ideal: 720 }, deviceId: els.cameraSelect.value ? { exact: els.cameraSelect.value } : undefined }, audio: false };
    state.cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
    els.cameraPreview.srcObject = state.cameraStream;
    await els.cameraPreview.play();
    els.captureBtn.disabled = false;
    els.cameraStatus.textContent = "Camera live. Position the reference and targets together.";
    await enumerateCameras();
  } catch (error) {
    els.captureBtn.disabled = true;
    els.cameraStatus.textContent = "Camera permission denied or unavailable. Use file or phone input.";
    toast("Could not start the camera.");
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
  }
  state.cameraStream = null;
  els.cameraPreview.srcObject = null;
  els.captureBtn.disabled = true;
}

async function enumerateCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((device) => device.kind === "videoinput");
  els.cameraSelect.innerHTML = cameras.map((camera, index) => `<option value="${camera.deviceId}">${camera.label || `Camera ${index + 1}`}</option>`).join("");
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
    if (!blob) return;
    state.blob = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
    state.sample = null;
    setImageReady(true);
    toast("Frame captured.");
  }, "image/jpeg", 0.92);
}

function validateCalibration() {
  const width = Number(els.referenceWidth.value);
  els.referenceWidthError.textContent = "";
  els.referenceWidth.classList.remove("invalid");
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
  try {
    const response = await fetch("/api/measure", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Measurement failed.");
    renderResult(data);
  } catch (error) {
    els.warningList.innerHTML = `<p>${escapeHtml(error.message)}</p>`;
    toast(error.message);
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
  els.scaleReadout.textContent = data.pixels_per_cm == null ? "— px/cm" : `${data.pixels_per_cm.toFixed(2)} px/cm`;
  els.objectCount.textContent = String(data.detected_count ?? state.objects.length);
  els.downloadImageBtn.disabled = !data.previews.annotated;
  els.exportCsvBtn.disabled = false;

  els.warningList.innerHTML = "";
  if (!data.warnings?.length) {
    els.warningList.innerHTML = "<p>No warnings.</p>";
  } else {
    data.warnings.forEach((warning) => {
      const item = document.createElement("p");
      item.textContent = warning;
      els.warningList.appendChild(item);
    });
  }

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
  document.querySelectorAll(".segmented button").forEach((button) => {
    const active = button.dataset.stage === stage;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  if (!state.sessionId) return;

  els.overlay.replaceChildren();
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
  els.overlay.replaceChildren();
  state.objects.forEach((object) => {
    const polygon = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    polygon.dataset.objectId = object.index;
    polygon.setAttribute("points", object.rectangle_px.points.map((point) => point.join(",")).join(" "));
    polygon.setAttribute("fill", "none");
    polygon.setAttribute("stroke", object.is_reference ? "#06B6D4" : "#10B981");
    polygon.setAttribute("stroke-width", "3");
    polygon.setAttribute("vector-effect", "non-scaling-stroke");
    polygon.style.cursor = "pointer";

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    const first = object.rectangle_px.points[0];
    label.setAttribute("x", String(first[0]));
    label.setAttribute("y", String(Math.max(first[1] - 8, 12)));
    label.setAttribute("fill", object.is_reference ? "#06B6D4" : "#10B981");
    label.setAttribute("font-size", "16");
    label.setAttribute("font-weight", "700");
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

els.overlay?.addEventListener("click", (event) => {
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
});

function setupInteractions() {
  document.querySelectorAll(".source-tab").forEach((tab) => tab.addEventListener("click", () => activateSource(tab.dataset.source)));
  els.fileInput.addEventListener("change", () => chooseFile(els.fileInput.files[0]));
  els.phoneInput.addEventListener("change", () => chooseFile(els.phoneInput.files[0]));
  els.sampleSelect.addEventListener("change", () => chooseSample(els.sampleSelect.value));
  els.loadSampleBtn.addEventListener("click", () => {
    activateSource("file");
    els.sampleSelect.focus();
  });

  els.dropZone.addEventListener("dragover", (event) => { event.preventEvent?.(); event.preventDefault(); els.dropZone.classList.add("dragging"); });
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

  els.downloadImageBtn.addEventListener("click", () => {
    if (state.sessionId) window.location.assign(`/api/export/image/${state.sessionId}`);
  });
  els.exportCsvBtn.addEventListener("click", () => {
    if (state.sessionId) window.location.assign(`/api/export/csv/${state.sessionId}`);
  });

  window.addEventListener("beforeunload", stopCamera);
}

cacheElements();
loadSamples();
enumerateCameras();
setupInteractions();
