const mriInput = document.getElementById("mriInput");
const ctInput = document.getElementById("ctInput");

const viewer = document.getElementById("imageViewer");
const preview = document.getElementById("smallPreview");
const statusEl = document.getElementById("status");
const analyzeBtn = document.getElementById("analyzeBtn");

const isLocalStaticServer =
    window.location.protocol === "file:" ||
    ["5500", "5501", "3000", "5173"].includes(window.location.port);

const API_BASE = isLocalStaticServer ? "http://127.0.0.1:8000" : "";

let currentImage = null;
let currentFile = null;
let currentScan = "MRI";
let zoom = 1;
let rotation = 0;
let history = [];
let activeDicomElement = null;
let currentObjectURL = null;

// Configure DICOM libraries
if (window.cornerstone && window.cornerstoneWADOImageLoader) {
    cornerstoneWADOImageLoader.external.cornerstone = cornerstone;
    cornerstoneWADOImageLoader.external.dicomParser = dicomParser;
}

// Tab switching (MRI / CT)
document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const type = tab.dataset.type || "MRI";
        currentScan = type;
        document.getElementById("scanType").value = type;
        document.getElementById("viewerTitle").textContent = type + " Scan Output";
    });
});

// MRI upload
mriInput.addEventListener("change", function () {
    const file = this.files[0];
    if (file) {
        uploadScan(file, "MRI");
    }
});

// CT upload
ctInput.addEventListener("change", function () {
    const file = this.files[0];
    if (file) {
        uploadScan(file, "CT");
    }
});

// Manual analyze button
analyzeBtn.addEventListener("click", () => {
    if (!currentFile) {
        alert("Upload an MRI or CT scan first.");
        return;
    }
    const matchingItem = history.find((item) => item.file === currentFile) || null;
    predictScan(currentFile, matchingItem);
});

function cleanupDicom() {
    if (activeDicomElement && window.cornerstone) {
        try {
            cornerstone.disable(activeDicomElement);
        } catch (_) {
            // Ignore if already disabled
        }
    }
    activeDicomElement = null;
}

function setActiveTab(type) {
    document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t.dataset.type === type);
    });
}

// Upload scan
async function uploadScan(file, type) {
    const isDicom =
        file.name.toLowerCase().endsWith(".dcm") ||
        file.type === "application/dicom";

    if (!isDicom && !file.type.startsWith("image/")) {
        alert("Please select a valid MRI or CT image.");
        return;
    }

    currentFile = file;
    currentScan = type;
    zoom = 1;
    rotation = 0;

    setActiveTab(type);
    document.getElementById("scanType").value = type;
    document.getElementById("viewerTitle").textContent = type + " Scan Output";

    document.getElementById("infoType").textContent = type;
    document.getElementById("infoFile").textContent = file.name;
    document.getElementById("infoFormat").textContent = isDicom
        ? "DICOM"
        : file.type || "Image";

    document.getElementById("fileInfo").textContent = "Selected: " + file.name;
    statusEl.textContent = "Loading scan...";

    if (currentObjectURL) {
        URL.revokeObjectURL(currentObjectURL);
        currentObjectURL = null;
    }

    if (isDicom) {
        await displayDicom(file);
    } else {
        displayNormalImage(file);
    }

    const historyItem = addToHistory(file, type);
    await predictScan(file, historyItem);
}

// Call FastAPI /predict endpoint
async function predictScan(file, historyItem = null) {
    const predStatus = document.getElementById("predictionStatus");
    const predClass = document.getElementById("predictedClass");
    const predConf = document.getElementById("predictionConfidence");
    const probList = document.getElementById("probabilitiesList");
    const predDisclaimer = document.getElementById("predictionDisclaimer");

    const nameLower = file.name.toLowerCase();
    const isJpgOrPng =
        file.type === "image/jpeg" ||
        file.type === "image/png" ||
        nameLower.endsWith(".jpg") ||
        nameLower.endsWith(".jpeg") ||
        nameLower.endsWith(".png");

    if (!isJpgOrPng) {
        predStatus.textContent = "Model prediction supports JPG/PNG only";
        predClass.textContent = "--";
        predConf.textContent = "--";
        probList.innerHTML = "";
        predDisclaimer.textContent = "";
        return;
    }

    if (historyItem && historyItem.prediction) {
        renderPrediction(historyItem.prediction);
        return;
    }

    predStatus.textContent = "Running model...";
    predClass.textContent = "--";
    predConf.textContent = "--";
    probList.innerHTML = "";

    try {
        const formData = new FormData();
        formData.append("file", file);

        const response = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            body: formData,
        });

        const rawText = await response.text();
        let data;
        try {
            data = JSON.parse(rawText);
        } catch (_) {
            throw new Error(`Server returned HTTP ${response.status}`);
        }

        if (!response.ok) {
            throw new Error(data.detail || `Server error (${response.status})`);
        }

        if (historyItem) {
            historyItem.prediction = data;
        }
        renderPrediction(data);
    } catch (err) {
        console.error("Prediction error:", err);
        predStatus.textContent = "Prediction error: " + err.message;
    }
}

function renderPrediction(data) {
    document.getElementById("predictionStatus").textContent = "Prediction complete";
    document.getElementById("predictedClass").textContent = data.predicted_class.replace(/_/g, " ");
    document.getElementById("predictionConfidence").textContent =
        (data.confidence * 100).toFixed(2) + "%";

    const probList = document.getElementById("probabilitiesList");
    probList.innerHTML = "";
    Object.entries(data.probabilities)
        .sort((a, b) => b[1] - a[1])
        .forEach(([label, score]) => {
            const p = document.createElement("p");
            p.textContent = `${label.replace(/_/g, " ")}: ${(score * 100).toFixed(2)}%`;
            probList.appendChild(p);
        });

    document.getElementById("predictionDisclaimer").textContent = data.disclaimer || "";
}

// Display JPG / PNG / WEBP
function displayNormalImage(file) {
    cleanupDicom();
    currentObjectURL = URL.createObjectURL(file);

    const img = document.createElement("img");
    img.src = currentObjectURL;
    img.alt = currentScan + " medical scan";

    img.onload = function () {
        viewer.innerHTML = "";
        viewer.appendChild(img);

        currentImage = img;

        preview.innerHTML = "";
        const smallImg = document.createElement("img");
        smallImg.src = currentObjectURL;
        preview.appendChild(smallImg);

        document.getElementById("imageDimensions").textContent =
            "Image dimensions: " + img.naturalWidth + " × " + img.naturalHeight;

        statusEl.textContent = "Image loaded successfully";
        updateZoom();
    };

    img.onerror = function () {
        statusEl.textContent = "Unable to display image";
    };
}

// Display DICOM (.dcm)
async function displayDicom(file) {
    if (!window.cornerstone || !window.cornerstoneWADOImageLoader) {
        alert("DICOM libraries could not load. Check your internet connection.");
        statusEl.textContent = "DICOM viewer unavailable";
        return;
    }

    try {
        cleanupDicom();
        viewer.innerHTML = "";

        const dicomElement = document.createElement("div");
        dicomElement.id = "dicomViewer";
        viewer.appendChild(dicomElement);

        cornerstone.enable(dicomElement);
        activeDicomElement = dicomElement;
        currentImage = null;

        const imageId = cornerstoneWADOImageLoader.wadouri.fileManager.add(file);
        const image = await cornerstone.loadImage(imageId);

        cornerstone.displayImage(dicomElement, image);

        document.getElementById("imageDimensions").textContent =
            "Image dimensions: " + image.columns + " × " + image.rows;

        preview.innerHTML = "<span>🩻</span><p>DICOM scan loaded</p>";
        statusEl.textContent = "DICOM scan loaded";
        updateZoom();
    } catch (error) {
        console.error("DICOM error:", error);
        statusEl.textContent = "DICOM loading failed";
        alert("Could not read this DICOM file. It may use an unsupported compression format.");
    }
}

// Zoom function
function updateZoom() {
    document.getElementById("zoomValue").textContent =
        "Zoom: " + Math.round(zoom * 100) + "%";

    if (activeDicomElement) {
        const viewport = cornerstone.getViewport(activeDicomElement);
        viewport.scale = zoom;
        cornerstone.setViewport(activeDicomElement, viewport);
    } else if (currentImage) {
        currentImage.style.transform = `scale(${zoom}) rotate(${rotation}deg)`;
    }
}

document.getElementById("zoomIn").addEventListener("click", () => {
    zoom = Math.min(zoom + 0.2, 4);
    updateZoom();
});

document.getElementById("zoomOut").addEventListener("click", () => {
    zoom = Math.max(zoom - 0.2, 0.4);
    updateZoom();
});

// Rotate image
document.getElementById("rotate").addEventListener("click", () => {
    if (activeDicomElement) {
        const viewport = cornerstone.getViewport(activeDicomElement);
        viewport.rotation += 90;
        cornerstone.setViewport(activeDicomElement, viewport);
    } else if (currentImage) {
        rotation = (rotation + 90) % 360;
        updateZoom();
    }
});

// Reset image
document.getElementById("reset").addEventListener("click", () => {
    zoom = 1;
    rotation = 0;

    if (activeDicomElement) {
        cornerstone.reset(activeDicomElement);
    }

    updateZoom();
});

// Download image
document.getElementById("download").addEventListener("click", () => {
    if (!currentFile) {
        alert("Upload an MRI or CT scan first.");
        return;
    }

    const link = document.createElement("a");
    link.href = URL.createObjectURL(currentFile);
    link.download = currentFile.name;

    document.body.appendChild(link);
    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

// Add uploaded scans to history
function addToHistory(file, type) {
    const item = {
        file: file,
        type: type,
        url: URL.createObjectURL(file),
        prediction: null,
    };

    history.unshift(item);

    // Keep last 5 scans
    if (history.length > 5) {
        const removed = history.pop();
        URL.revokeObjectURL(removed.url);
    }

    renderHistory();
    return item;
}

// Show scan history
function renderHistory() {
    const list = document.getElementById("thumbnailList");
    list.innerHTML = "";

    history.forEach((item, index) => {
        const thumb = document.createElement("div");
        thumb.className = "thumbnail";

        if (index === 0) {
            thumb.classList.add("active");
        }

        if (item.file.name.toLowerCase().endsWith(".dcm")) {
            thumb.innerHTML =
                `<div class="small-preview">
                    <span>🩻</span>
                    <p>${item.type}</p>
                </div>`;
        } else {
            const img = document.createElement("img");
            img.src = item.url;
            img.alt = item.type + " thumbnail";
            thumb.appendChild(img);
        }

        thumb.addEventListener("click", async () => {
            currentFile = item.file;
            currentScan = item.type;
            zoom = 1;
            rotation = 0;

            setActiveTab(item.type);
            document.getElementById("scanType").value = item.type;
            document.getElementById("viewerTitle").textContent = item.type + " Scan Output";
            document.getElementById("infoType").textContent = item.type;
            document.getElementById("infoFile").textContent = item.file.name;
            document.getElementById("fileInfo").textContent = "Selected: " + item.file.name;
            document.getElementById("infoFormat").textContent = item.file.name
                .toLowerCase()
                .endsWith(".dcm")
                ? "DICOM"
                : item.file.type || "Image";

            if (currentObjectURL) {
                URL.revokeObjectURL(currentObjectURL);
                currentObjectURL = null;
            }

            if (item.file.name.toLowerCase().endsWith(".dcm")) {
                await displayDicom(item.file);
            } else {
                displayNormalImage(item.file);
            }

            document.querySelectorAll(".thumbnail").forEach((t) => t.classList.remove("active"));
            thumb.classList.add("active");

            await predictScan(item.file, item);
        });

        list.appendChild(thumb);
    });
}