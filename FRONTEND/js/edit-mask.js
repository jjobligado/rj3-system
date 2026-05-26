/**
 * edit-mask.js — Pixel-perfect masking tool for manual ROI/RONI editing.
 *
 * Architecture:
 *   - imageCanvas: displays the original uncompressed image
 *   - maskCanvas: green (ROI) / red (RONI) overlay with configurable opacity
 *   - drawCanvas: captures mouse/touch drawing events
 *
 * Features:
 *   - Paint-in (green/ROI) and Paint-out (red/RONI) tools
 *   - Brush size 1-100px, opacity 0-100%
 *   - Detected ROI/RONI sidebar (read-only analysis)
 *   - Quality sliders with ImageMagick-aware defaults
 *   - Apply & Reprocess flow: serialize mask, store in IDB, redirect to processing.php
 */

const API_BASE = 'http://localhost:8000';

// ──────── Session ID ──────────────────────────────────────────
function getSessionId() {
    let sid = sessionStorage.getItem('roi_session_id');
    if (!sid) {
        sid = crypto.randomUUID();
        sessionStorage.setItem('roi_session_id', sid);
    }
    return sid;
}
const SESSION_ID = getSessionId();

// ──────── IndexedDB ───────────────────────────────────────────
const IDB_NAME = 'ROICompressorDB';
const IDB_VERSION = 3;

function openDB() {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open(IDB_NAME, IDB_VERSION);
        req.onupgradeneeded = e => {
            const db = e.target.result;
            if (!db.objectStoreNames.contains('files')) db.createObjectStore('files');
            if (!db.objectStoreNames.contains('results')) db.createObjectStore('results');
            if (!db.objectStoreNames.contains('batch_queue')) db.createObjectStore('batch_queue');
        };
        req.onsuccess = e => resolve(e.target.result);
        req.onerror = e => reject(e.target.error);
    });
}

async function idbGet(storeName, key) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, 'readonly');
        const req = tx.objectStore(storeName).get(key);
        req.onsuccess = () => resolve(req.result);
        req.onerror = e => reject(e.target.error);
    });
}

async function idbPut(storeName, key, val) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, 'readwrite');
        tx.objectStore(storeName).put(val, key);
        tx.oncomplete = () => resolve();
        tx.onerror = e => reject(e.target.error);
    });
}

// ──────── DOM Refs ────────────────────────────────────────────
const imageCanvas = document.getElementById('imageCanvas');
const maskCanvas = document.getElementById('maskCanvas');
const drawCanvas = document.getElementById('drawCanvas');
const imageCtx = imageCanvas.getContext('2d');
const maskCtx = maskCanvas.getContext('2d');
const drawCtx = drawCanvas.getContext('2d');

const paintInBtn = document.getElementById('paintInBtn');
const paintOutBtn = document.getElementById('paintOutBtn');
const brushSizeInput = document.getElementById('brushSizeInput');
const brushSizeVal = document.getElementById('brushSizeVal');
const opacityInput = document.getElementById('opacityInput');
const opacityVal = document.getElementById('opacityVal');
const brushPreview = document.getElementById('brushPreview');
const cursorPos = document.getElementById('cursorPos');

const manualQualityToggle = document.getElementById('manualQualityToggle');
const qualityPanel = document.getElementById('qualityPanel');
const roiQualitySlider = document.getElementById('roiQualitySlider');
const roniQualitySlider = document.getElementById('roniQualitySlider');
const roiQualityVal = document.getElementById('roiQualityVal');
const roniQualityVal = document.getElementById('roniQualityVal');

const roiList = document.getElementById('roiList');
const objectCountBadge = document.getElementById('objectCountBadge');
const applyBtn = document.getElementById('applyBtn');

const canvasZoomIn = document.getElementById('canvasZoomIn');
const canvasZoomOut = document.getElementById('canvasZoomOut');
const canvasZoomVal = document.getElementById('canvasZoomVal');
const canvasArea = document.getElementById('canvasArea');

// ──────── State ──────────────────────────────────────────────
let currentTool = 'paint-in';  // 'paint-in' or 'paint-out'
let brushSize = 32;
let maskOpacity = 0.5;
let isDrawing = false;
let canvasZoom = 1;
let originalRequestId = null;
let resultData = null;
let detectedRegions = [];
let imageWidth = 0;
let imageHeight = 0;

// Mask canvas internal resolution (may be downscaled for performance)
let maskWidth = 0;
let maskHeight = 0;
let maskDownscaleFactor = 1.0;  // read from /api/v1/settings

// Internal mask data: 0 = RONI/background (red), 1 = ROI (green)
let maskData = null;  // Uint8Array[maskWidth * maskHeight]

// RAF-based render batching
let needsRender = false;

// Last draw position for line interpolation
let lastDrawPos = null;

// ──────── Tool Selection ─────────────────────────────────────
paintInBtn.addEventListener('click', () => {
    currentTool = 'paint-in';
    paintInBtn.classList.add('active');
    paintOutBtn.classList.remove('active');
});

paintOutBtn.addEventListener('click', () => {
    currentTool = 'paint-out';
    paintOutBtn.classList.add('active');
    paintInBtn.classList.remove('active');
});

// ──────── Brush Size ─────────────────────────────────────────
brushSizeInput.addEventListener('input', () => {
    brushSize = parseInt(brushSizeInput.value);
    brushSizeVal.textContent = brushSize + ' px';
    updateBrushPreview();
});

// ──────── Mask Opacity ───────────────────────────────────────
opacityInput.addEventListener('input', () => {
    maskOpacity = parseInt(opacityInput.value) / 100;
    opacityVal.textContent = opacityInput.value + '%';
    scheduleRender();
});

// ──────── Manual Quality Override ────────────────────────────
manualQualityToggle.addEventListener('change', () => {
    if (manualQualityToggle.checked) {
        qualityPanel.classList.remove('disabled');
    } else {
        qualityPanel.classList.add('disabled');
    }
});

roiQualitySlider.addEventListener('input', () => {
    roiQualityVal.textContent = roiQualitySlider.value + '%';
});
roniQualitySlider.addEventListener('input', () => {
    roniQualityVal.textContent = roniQualitySlider.value + '%';
});

// ──────── Zoom ───────────────────────────────────────────────
canvasZoomIn.addEventListener('click', () => {
    canvasZoom = Math.min(canvasZoom + 0.25, 5);
    applyCanvasZoom();
});
canvasZoomOut.addEventListener('click', () => {
    canvasZoom = Math.max(canvasZoom - 0.25, 0.25);
    applyCanvasZoom();
});

function applyCanvasZoom() {
    canvasZoomVal.textContent = Math.round(canvasZoom * 100) + '%';
    const t = `scale(${canvasZoom})`;
    imageCanvas.style.transform = t;
    maskCanvas.style.transform = t;
    drawCanvas.style.transform = t;
}

// ──────── Brush Preview ──────────────────────────────────────
function updateBrushPreview() {
    // We need the ACTUAL screen width of the canvas to calculate the brush's visual size.
    // drawCanvas.getBoundingClientRect() accounts for both CSS 'width' and 'transform: scale()'.
    const rect = drawCanvas.getBoundingClientRect();
    const screenToMaskRatio = rect.width / maskWidth;
    
    // The visual size must match how many screen pixels 'brushSize' mask pixels occupy.
    const visualSize = brushSize * screenToMaskRatio;

    brushPreview.style.width = visualSize + 'px';
    brushPreview.style.height = visualSize + 'px';
    brushPreview.style.borderColor = currentTool === 'paint-in'
        ? 'rgba(0,255,102,0.7)' : 'rgba(255,0,85,0.7)';
}

canvasArea.addEventListener('mousemove', (e) => {
    brushPreview.style.display = 'block';
    brushPreview.style.left = e.clientX + 'px';
    brushPreview.style.top = e.clientY + 'px';
    updateBrushPreview();
});
canvasArea.addEventListener('mouseleave', () => {
    brushPreview.style.display = 'none';
});

// ──────── Coordinate Mapping ─────────────────────────────────
// getBoundingClientRect() already accounts for CSS scale() transform,
// so we must NOT divide by canvasZoom separately. Instead, we use the
// ratio of internal canvas resolution to displayed CSS size.
// Additionally, map from image coords → mask coords using downscale factor.
function getCanvasPos(e) {
    const rect = drawCanvas.getBoundingClientRect();
    const clientX = e.clientX || (e.touches && e.touches[0]?.clientX) || 0;
    const clientY = e.clientY || (e.touches && e.touches[0]?.clientY) || 0;

    // rect already reflects CSS transform (scale).
    // Map from CSS coords → internal canvas pixel coords (mask space).
    const scaleX = maskWidth / rect.width;
    const scaleY = maskHeight / rect.height;

    const x = (clientX - rect.left) * scaleX;
    const y = (clientY - rect.top) * scaleY;

    return { x, y };
}

// ──────── Drawing Events ─────────────────────────────────────
drawCanvas.addEventListener('mousedown', startDraw);
drawCanvas.addEventListener('touchstart', startDraw, { passive: false });

function startDraw(e) {
    e.preventDefault();
    isDrawing = true;
    const pos = getCanvasPos(e);
    lastDrawPos = pos;
    paintAt(pos.x, pos.y);
    scheduleRender();
}

document.addEventListener('mousemove', onDraw);
document.addEventListener('touchmove', onDraw, { passive: false });

function onDraw(e) {
    if (!isDrawing) return;
    e.preventDefault();
    const pos = getCanvasPos(e);
    if (pos) {
        // Interpolate between last position and current for smooth strokes
        if (lastDrawPos) {
            paintLine(lastDrawPos.x, lastDrawPos.y, pos.x, pos.y);
        } else {
            paintAt(pos.x, pos.y);
        }
        lastDrawPos = pos;
        cursorPos.textContent = `${Math.round(pos.x)}, ${Math.round(pos.y)}`;
        scheduleRender();
    }
}

document.addEventListener('mouseup', stopDraw);
document.addEventListener('touchend', stopDraw);

function stopDraw() {
    isDrawing = false;
    lastDrawPos = null;
}

// ──────── Paint Functions ────────────────────────────────────
function paintAt(cx, cy) {
    if (!maskData) return;
    const value = currentTool === 'paint-in' ? 1 : 0;
    const r = Math.ceil(brushSize / 2);
    const rSq = r * r;

    const xMin = Math.max(0, Math.round(cx - r));
    const xMax = Math.min(maskWidth - 1, Math.round(cx + r));
    const yMin = Math.max(0, Math.round(cy - r));
    const yMax = Math.min(maskHeight - 1, Math.round(cy + r));

    for (let py = yMin; py <= yMax; py++) {
        const dy = py - cy;
        const rowOffset = py * maskWidth;
        for (let px = xMin; px <= xMax; px++) {
            const dx = px - cx;
            if (dx * dx + dy * dy <= rSq) {
                maskData[rowOffset + px] = value;
            }
        }
    }
}

function paintLine(x0, y0, x1, y1) {
    const dist = Math.hypot(x1 - x0, y1 - y0);
    // Paint every 0.5 pixels along the line for smooth coverage
    const steps = Math.max(1, Math.ceil(dist * 2));
    for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = x0 + (x1 - x0) * t;
        const y = y0 + (y1 - y0) * t;
        paintAt(x, y);
    }
}

// ──────── RAF-batched Render ─────────────────────────────────
function scheduleRender() {
    if (!needsRender) {
        needsRender = true;
        requestAnimationFrame(() => {
            renderMask();
            needsRender = false;
        });
    }
}

function renderMask() {
    if (!maskData) return;

    maskCtx.clearRect(0, 0, maskWidth, maskHeight);
    const imgData = maskCtx.createImageData(maskWidth, maskHeight);
    const pixels = imgData.data;

    const alpha = Math.round(maskOpacity * 180);

    for (let i = 0; i < maskData.length; i++) {
        const idx = i * 4;
        if (maskData[i] === 1) {
            // ROI: green
            pixels[idx] = 0;
            pixels[idx + 1] = 255;
            pixels[idx + 2] = 102;
            pixels[idx + 3] = alpha;
        } else {
            // RONI / background: red
            pixels[idx] = 255;
            pixels[idx + 1] = 0;
            pixels[idx + 2] = 85;
            pixels[idx + 3] = alpha;
        }
    }

    maskCtx.putImageData(imgData, 0, 0);
}

// ──────── Scale canvases to fit in view ─────────────────────
function fitCanvasesToView() {
    if (imageWidth === 0 || imageHeight === 0) return;

    const areaRect = canvasArea.getBoundingClientRect();
    // Allow slightly more margin on mobile to account for toolbars
    const margin = areaRect.width < 600 ? 0.95 : 0.85;
    const maxW = areaRect.width * margin;
    const maxH = areaRect.height * margin;

    const scale = Math.min(maxW / imageWidth, maxH / imageHeight, 1);
    const displayW = imageWidth * scale;
    const displayH = imageHeight * scale;

    // imageCanvas: full resolution for crisp display
    imageCanvas.style.width  = displayW + 'px';
    imageCanvas.style.height = displayH + 'px';

    // maskCanvas + drawCanvas: downscaled resolution for fast painting
    [maskCanvas, drawCanvas].forEach(c => {
        c.style.width  = displayW + 'px';
        c.style.height = displayH + 'px';
    });
}

window.addEventListener('resize', fitCanvasesToView);

// ──────── Initialize from IDB ────────────────────────────────
(async function init() {
    originalRequestId = sessionStorage.getItem('edit_mask_request_id');
    if (!originalRequestId) {
        alert('No image selected for editing. Redirecting to results.');
        window.location.href = 'results.php';
        return;
    }

    // Fetch downscale factor from backend settings
    try {
        const settingsRes = await fetch(`${API_BASE}/api/v1/settings`);
        if (settingsRes.ok) {
            const settings = await settingsRes.json();
            maskDownscaleFactor = parseFloat(settings.mask_downscale_factor) || 1.0;
            // Clamp to safe range
            maskDownscaleFactor = Math.max(0.1, Math.min(1.0, maskDownscaleFactor));
        }
    } catch (e) {
        maskDownscaleFactor = 1.0;
    }

    // Try to load result data from batch_queue
    const batch = await idbGet('batch_queue', SESSION_ID);
    if (batch) {
        const entry = batch.results.find(r => r.request_id === originalRequestId);
        if (entry && entry.result_data) {
            resultData = entry.result_data;
        }
    }

    // Fallback to legacy results
    if (!resultData) {
        resultData = await idbGet('results', 'latestResults');
    }

    if (!resultData || !resultData.images) {
        alert('No image data found. Redirecting to results.');
        window.location.href = 'results.php';
        return;
    }

    // Load the original image onto canvas
    const img = new Image();
    img.onload = () => {
        imageWidth = img.naturalWidth;
        imageHeight = img.naturalHeight;

        // Compute mask canvas dimensions (downscaled for performance)
        maskWidth  = Math.round(imageWidth  * maskDownscaleFactor);
        maskHeight = Math.round(imageHeight * maskDownscaleFactor);

        // imageCanvas: full resolution for crisp display
        imageCanvas.width  = imageWidth;
        imageCanvas.height = imageHeight;

        // maskCanvas + drawCanvas: downscaled resolution for fast painting
        [maskCanvas, drawCanvas].forEach(c => {
            c.width  = maskWidth;
            c.height = maskHeight;
        });

        fitCanvasesToView();

        // Draw original image
        imageCtx.drawImage(img, 0, 0);

        // Initialize mask data at downscaled dimensions
        maskData = new Uint8Array(maskWidth * maskHeight);

        // Populate detected ROIs
        populateDetectedROIs();

        // Set quality defaults based on estimated quality
        setQualityDefaults();
    };
    img.src = 'data:image/jpeg;base64,' + resultData.images.original_base64;
})();

// ──────── Decode mask_base64 PNG to boolean array ────────────
function decodeMaskBase64(base64Str) {
    return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
            // Draw onto an offscreen canvas at MASK dimensions (downscaled)
            const c = document.createElement('canvas');
            c.width = maskWidth;
            c.height = maskHeight;
            const ctx = c.getContext('2d');
            ctx.drawImage(img, 0, 0, maskWidth, maskHeight);
            const data = ctx.getImageData(0, 0, maskWidth, maskHeight).data;

            // Build boolean array: pixel is true if any channel > 127
            const mask = new Uint8Array(maskWidth * maskHeight);
            for (let i = 0; i < mask.length; i++) {
                mask[i] = data[i * 4] > 127 ? 1 : 0;
            }
            resolve(mask);
        };
        img.onerror = () => resolve(null);
        img.src = 'data:image/png;base64,' + base64Str;
    });
}

// ──────── Populate Detected ROIs (read-only sidebar) ─────────
function populateDetectedROIs() {
    const detOverview = resultData.detection_overview || {};
    const regions = detOverview.roi_regions || [];
    detectedRegions = regions;

    const objectCount = detOverview.num_objects_detected || regions.length;
    objectCountBadge.textContent = objectCount + ' Object' + (objectCount !== 1 ? 's' : '');

    roiList.innerHTML = '';

    regions.forEach((region) => {
        const isROI = region.region_type !== 'background';
        const objects = region.detected_objects || [];

        if (objects.length > 0) {
            objects.forEach((obj) => {
                createROIItem(obj.class_name, obj.confidence, region.area_percentage, isROI);
            });
        } else {
            const label = region.region_type === 'background' ? 'BACKGROUND' : `REGION ${region.region_id}`;
            createROIItem(label, 0, region.area_percentage, isROI);
        }
    });

    // Apply pixel-perfect detection masks from base64 PNGs
    applyDetectionMask();
}

function createROIItem(label, confidence, areaPercent, isROI) {
    const item = document.createElement('div');
    item.className = 'roi-item';

    const confStr = confidence > 0 ? `${(confidence * 100).toFixed(0)}%` : '';
    const areaStr = areaPercent ? `${(areaPercent * 100).toFixed(1)}%` : '';
    const typeLabel = isROI ? 'ROI' : 'RONI';
    const typeColor = isROI ? 'var(--accent)' : 'var(--text-muted)';

    item.innerHTML = `
        <div style="width:32px;height:32px;border-radius:4px;background:${isROI ? 'rgba(0,255,102,0.2)' : 'rgba(255,0,85,0.2)'};display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <span style="font-size:10px;font-weight:700;color:${typeColor};">${typeLabel}</span>
        </div>
        <div style="flex:1;">
            <div class="font-bold text-sm">${label.toUpperCase()}</div>
            <div class="text-xs" style="color:${typeColor};">${confStr}${areaStr ? (confStr ? ' · ' : '') + areaStr + ' area' : ''}</div>
        </div>
    `;

    roiList.appendChild(item);
}

async function applyDetectionMask() {
    if (!maskData) return;

    // Reset mask
    maskData.fill(0);

    // Apply pixel-perfect segmentation masks from base64 PNGs
    for (const region of detectedRegions) {
        const maskB64 = region.mask_base64;
        if (!maskB64) continue;
        const isROI = region.region_type !== 'background';
        const value = isROI ? 1 : 2;

        const decoded = await decodeMaskBase64(maskB64);
        if (!decoded) continue;

        for (let i = 0; i < decoded.length; i++) {
            if (decoded[i] === 1) {
                maskData[i] = value;
            }
        }
    }

    renderMask();
}

// ──────── Quality Defaults ───────────────────────────────────
async function setQualityDefaults() {
    // Default system values
    let roiDefault = 90;
    let roniDefault = 70;

    // Load the quality values CURRENTLY applied to this image
    if (resultData && resultData.summary) {
        if (resultData.summary.roi_quality !== undefined) {
            roiDefault = resultData.summary.roi_quality;
        }
        if (resultData.summary.bg_quality !== undefined) {
            roniDefault = resultData.summary.bg_quality;
        }
    }

    // Update UI Sliders to match current image state
    roiQualitySlider.value = roiDefault;
    roniQualitySlider.value = roniDefault;
    roiQualityVal.textContent = roiDefault + '%';
    roniQualityVal.textContent = roniDefault + '%';

    // The toggle starts OFF by default for every edit session.
    // "OFF" means "Maintain Current Quality" (inheritance).
    manualQualityToggle.checked = false;
    qualityPanel.classList.add('disabled');
}

// ──────── Apply & Reprocess ──────────────────────────────────
applyBtn.addEventListener('click', async () => {
    applyBtn.textContent = 'Preparing…';
    applyBtn.disabled = true;

    try {
        // 1. Serialize a clean binary mask: white (255) = ROI, black (0) = non-ROI
        //    Export at maskWidth x maskHeight (downscaled); backend resizes it back
        //    to full image dimensions via PIL.Image.resize(NEAREST) automatically.
        const binCanvas = document.createElement('canvas');
        binCanvas.width = maskWidth;
        binCanvas.height = maskHeight;
        const binCtx = binCanvas.getContext('2d');
        const binImg = binCtx.createImageData(maskWidth, maskHeight);
        const binPx = binImg.data;
        for (let i = 0; i < maskData.length; i++) {
            const v = maskData[i] === 1 ? 255 : 0; // 1 = ROI → white, else black
            const idx = i * 4;
            binPx[idx] = v;
            binPx[idx + 1] = v;
            binPx[idx + 2] = v;
            binPx[idx + 3] = 255;
        }
        binCtx.putImageData(binImg, 0, 0);
        const maskBase64 = binCanvas.toDataURL('image/png').split(',')[1];

        // 2. Reuse the original request_id so the result overrides the original
        const reuseRequestId = originalRequestId;

        // 3. Build mask settings
        const maskSettings = {
            mask_base64: maskBase64,
            skip_detection: true,
        };

        // Quality Inheritance Logic:
        // If Toggle is ON: Use slider values (override)
        // If Toggle is OFF: Use whatever is already in resultData (maintain)
        if (manualQualityToggle.checked) {
            maskSettings.roi_quality = parseInt(roiQualitySlider.value);
            maskSettings.bg_quality = parseInt(roniQualitySlider.value);
        } else if (resultData && resultData.summary) {
            // Explicitly inherit current values so processing.php doesn't fall back to session defaults
            if (resultData.summary.roi_quality !== undefined) {
                maskSettings.roi_quality = resultData.summary.roi_quality;
            }
            if (resultData.summary.bg_quality !== undefined) {
                maskSettings.bg_quality = resultData.summary.bg_quality;
            }
        }

        await idbPut('files', `mask_${reuseRequestId}`, maskSettings);

        // 4. Sync to global settings for consistency in UI elsewhere
        const globalSettings = await idbGet('files', 'settings') || {};
        if (maskSettings.roi_quality !== undefined) globalSettings.roi_quality = maskSettings.roi_quality;
        if (maskSettings.bg_quality !== undefined) globalSettings.bg_quality = maskSettings.bg_quality;
        // Global manual_mode is only updated if the user explicitly used the toggle here
        if (manualQualityToggle.checked) {
            globalSettings.manual_mode = true;
        }
        await idbPut('files', 'settings', globalSettings);

        // 5. Set as current request for processing.php
        await idbPut('files', 'currentRequestId', reuseRequestId);

        // 5. Override existing batch entry (reset to queued)
        const batch = await idbGet('batch_queue', SESSION_ID);
        if (batch) {
            const entry = batch.results.find(r => r.request_id === reuseRequestId);
            if (entry) {
                entry.status = 'queued';
                entry.result_data = null; // clear old result so it gets replaced
            }
            await idbPut('batch_queue', SESSION_ID, batch);
        }

        // 6. Mark which request_id to auto-select on results page
        sessionStorage.setItem('reprocessed_request_id', reuseRequestId);

        // 7. Redirect to processing.php (single image reprocess)
        window.location.href = 'processing.php';
    } catch (err) {
        console.error('Failed to prepare reprocess:', err);
        alert('Failed to prepare reprocess. Please try again.');
        applyBtn.textContent = 'Apply & Reprocess';
        applyBtn.disabled = false;
    }
});
