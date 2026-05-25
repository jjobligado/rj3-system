/**
 * results.js — Results page logic for the Adaptive ROI Compressor.
 *
 * Session-Isolated Multi-Image View:
 *  - Loads results from batch_queue[session_id]
 *  - Right sidebar shows all images in session
 *  - Polls IDB for new results if batch is still running
 *  - Click sidebar item → load into comparison view
 *  - ROI toggle, zoom, download per-selected image
 *  - Edit Mask button passes selected image data to edit-mask.php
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
const beforeImg = document.getElementById('beforeImg');
const afterImg = document.getElementById('afterImg');
const modifiedImg = document.getElementById('modifiedImg');
const sliderHandle = document.getElementById('sliderHandle');
const compContainer = document.getElementById('compContainer');
const scrollContainer = document.getElementById('scrollContainer');
const comparisonInner = document.getElementById('comparisonInner');

const ssimValue = document.getElementById('ssimValue');
const origSizeLabel = document.getElementById('origSizeLabel');
const origResLabel = document.getElementById('origResLabel');
const compSizeLabel = document.getElementById('compSizeLabel');
const compReductionLabel = document.getElementById('compReductionLabel');
const compFormatLabel = document.getElementById('compFormatLabel');

const metricInput = document.getElementById('metricInput');
const metricDetect = document.getElementById('metricDetect');
const metricDecide = document.getElementById('metricDecide');
const metricCompress = document.getElementById('metricCompress');
const metricTotal = document.getElementById('metricTotal');

const roiToggle = document.getElementById('roiToggle');
const zoomIn = document.getElementById('zoomIn');
const zoomOut = document.getElementById('zoomOut');
const zoomVal = document.getElementById('zoomVal');

const imageCount = document.getElementById('imageCount');
const imageTotal = document.getElementById('imageTotal');
const resultList = document.getElementById('resultList');
const downloadBtn = document.getElementById('downloadBtn');
const editMaskBtn = document.getElementById('editMaskBtn');

// ──────── State ──────────────────────────────────────────────
let allResults = [];     // Array of { request_id, filename, status, result_data }
let selectedIndex = 0;
let currentZoom = 1;
let showROIBoxes = true;
let batchStillRunning = false;
let pollInterval = null;

// ──────── Initialize ─────────────────────────────────────────
(async function init() {
    const batch = await idbGet('batch_queue', SESSION_ID);

    if (!batch || !batch.results || batch.results.length === 0) {
        // Fallback: try legacy single-result
        const legacy = await idbGet('results', 'latestResults');
        if (legacy) {
            allResults = [{
                request_id: legacy.request_id || 'legacy',
                filename: legacy.summary?.original_filename || 'image',
                status: 'completed',
                result_data: legacy,
            }];
        } else {
            resultList.innerHTML = '<p class="text-muted text-sm" style="padding:1rem;">No results found</p>';
            return;
        }
    } else {
        allResults = batch.results;
    }

    // Check if batch is still running
    batchStillRunning = allResults.some(r => r.status === 'queued' || r.status === 'processing');

    renderSidebar();

    // Auto-select: prefer reprocessed image if coming from edit-mask
    const reprocessedId = sessionStorage.getItem('reprocessed_request_id');
    let autoSelectIdx = -1;

    if (reprocessedId) {
        sessionStorage.removeItem('reprocessed_request_id');
        autoSelectIdx = allResults.findIndex(r => r.request_id === reprocessedId && r.status === 'completed');
    }

    // Fallback to first completed result
    if (autoSelectIdx < 0) {
        autoSelectIdx = allResults.findIndex(r => r.status === 'completed');
    }

    if (autoSelectIdx >= 0) {
        selectImage(autoSelectIdx);
    }

    // Poll for new results if batch is still running
    if (batchStillRunning) {
        pollInterval = setInterval(pollForUpdates, 2500);
    }
})();

async function pollForUpdates() {
    const batch = await idbGet('batch_queue', SESSION_ID);
    if (!batch) return;

    const oldCount = allResults.filter(r => r.status === 'completed').length;
    allResults = batch.results;
    const newCount = allResults.filter(r => r.status === 'completed').length;

    if (newCount > oldCount) {
        renderSidebar();
    }

    batchStillRunning = allResults.some(r => r.status === 'queued' || r.status === 'processing');
    if (!batchStillRunning && pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
        renderSidebar();
    }
}

// ──────── Sidebar ────────────────────────────────────────────
function renderSidebar() {
    const completed = allResults.filter(r => r.status === 'completed');
    imageCount.textContent = completed.length;
    imageTotal.textContent = allResults.length;

    resultList.innerHTML = '';

    allResults.forEach((entry, idx) => {
        const item = document.createElement('div');
        item.className = 'result-item' + (idx === selectedIndex ? ' active' : '');
        item.dataset.index = idx;

        // Thumbnail
        let thumbSrc = 'assets/icons/image.svg';
        if (entry.status === 'completed' && entry.result_data?.images?.original_base64) {
            thumbSrc = 'data:image/jpeg;base64,' + entry.result_data.images.original_base64;
        }

        // Size info
        let sizeInfo = '';
        let reductionBadge = '';
        if (entry.status === 'completed' && entry.result_data?.summary) {
            const s = entry.result_data.summary;
            const compressedKB = (s.compressed_size_bytes / 1024).toFixed(1);
            sizeInfo = `${compressedKB} KB`;
            const rd = s.size_reduction_percent;
            reductionBadge = `<span class="text-xs text-accent">-${rd.toFixed(1)}%</span>`;
        }

        // Status badge
        let statusBadge = '';
        const statusColors = {
            completed: 'var(--accent)',
            processing: '#ffcc00',
            queued: 'var(--text-muted)',
            error: 'var(--danger)',
            skipped: 'var(--text-muted)',
        };
        const statusColor = statusColors[entry.status] || 'var(--text-muted)';
        if (entry.status !== 'completed') {
            statusBadge = `<span class="text-xs" style="color:${statusColor};text-transform:uppercase;">${entry.status}</span>`;
        }

        item.innerHTML = `
            <img src="${thumbSrc}" class="result-thumb" alt="">
            <div style="flex:1;min-width:0;">
                <div class="text-sm font-bold" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${entry.filename}</div>
                <div style="display:flex;gap:6px;align-items:center;">
                    <span class="text-xs text-muted">${sizeInfo}</span>
                    ${reductionBadge}
                    ${statusBadge}
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:0;">
                ${entry.status === 'completed' ? `
                    <button class="download-individual-btn" data-index="${idx}" style="background:none;border:none;color:var(--accent);cursor:pointer;padding:8px;opacity:0.8;display:flex;align-items:center;" title="Download">
                        <img src="assets/icons/download.svg" width="16" style="filter: brightness(0) saturate(100%) invert(64%) sepia(91%) saturate(1915%) hue-rotate(97deg) brightness(113%) contrast(118%);">
                    </button>
                ` : ''}
                <button class="delete-result-btn" data-index="${idx}" style="background:none;border:none;color:var(--danger);cursor:pointer;padding:8px;opacity:0.8;display:flex;align-items:center;" title="Remove">
                    <img src="assets/icons/cancel.svg" width="16" style="filter: brightness(0) saturate(100%) invert(26%) sepia(89%) saturate(6184%) hue-rotate(352deg) brightness(101%) contrast(105%);">
                </button>
            </div>
        `;

        item.addEventListener('click', (e) => {
            if (e.target.closest('.delete-result-btn')) return;
            
            // Select image for any click (including download button)
            if (entry.status === 'completed') selectImage(idx);

            // If it was the download button, trigger download
            if (e.target.closest('.download-individual-btn')) {
                downloadImage(idx);
            }
        });

        resultList.appendChild(item);
    });

    // Attach handlers
    document.querySelectorAll('.delete-result-btn').forEach(btn => {
        btn.addEventListener('click', async (e) => {
            e.stopPropagation();
            const idx = parseInt(btn.dataset.index);
            await deleteResult(idx);
        });
    });

    document.querySelectorAll('.download-individual-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const idx = parseInt(btn.dataset.index);
            downloadImage(idx);
        });
    });
}

async function deleteResult(idx) {
    allResults.splice(idx, 1);

    // Update IDB
    const batch = await idbGet('batch_queue', SESSION_ID);
    if (batch) {
        batch.results = allResults;
        batch.processed = allResults.filter(r => r.status === 'completed').length;
        batch.total = allResults.length;
        await idbPut('batch_queue', SESSION_ID, batch);
    }

    if (selectedIndex >= allResults.length) selectedIndex = Math.max(0, allResults.length - 1);
    renderSidebar();

    const firstCompleted = allResults.findIndex(r => r.status === 'completed');
    if (firstCompleted >= 0) selectImage(firstCompleted);
}

// ──────── Load Image into Comparison View ────────────────────
function selectImage(idx) {
    selectedIndex = idx;
    const entry = allResults[idx];
    if (!entry || entry.status !== 'completed' || !entry.result_data) return;

    const result = entry.result_data;
    const summary = result.summary || {};
    const images = result.images || {};

    // Update comparison images
    const origSrc = showROIBoxes && images.original_with_boxes_base64
        ? 'data:image/jpeg;base64,' + images.original_with_boxes_base64
        : 'data:image/jpeg;base64,' + images.original_base64;
    beforeImg.src = origSrc;

    // Compressed image (handle HEIC preview)
    const compFormat = images.compressed_format || 'jpg';
    const isHeic = compFormat === 'heic' || compFormat === 'heif';
    if (isHeic && images.compressed_preview_base64) {
        afterImg.src = 'data:image/jpeg;base64,' + images.compressed_preview_base64;
    } else {
        const mimeMap = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp' };
        const mime = mimeMap[compFormat] || 'image/jpeg';
        afterImg.src = `data:${mime};base64,${images.compressed_base64}`;
    }

    // SSIM
    const ssim = summary.ssim_overall || 0;
    ssimValue.textContent = (ssim * 100).toFixed(1) + '%';

    // Sizes
    const origBytes = summary.original_size_bytes || 0;
    const compBytes = summary.compressed_size_bytes || 0;
    origSizeLabel.textContent = formatBytes(origBytes);
    if (summary.original_resolution) {
        origResLabel.textContent = `${summary.original_resolution.width}×${summary.original_resolution.height}`;
    }
    compSizeLabel.innerHTML = `${formatBytes(compBytes)} <span class="text-accent" id="compReductionLabel">-${(summary.size_reduction_percent || 0).toFixed(1)}%</span>`;
    compFormatLabel.textContent = (summary.compressed_format || compFormat).toUpperCase();

    // Timing metrics
    metricInput.textContent = `${(summary.time_input || 0).toFixed(0)}ms`;
    metricDetect.textContent = `${(summary.time_detect || 0).toFixed(0)}ms`;
    metricDecide.textContent = `${Math.max(1, (summary.time_decide || 0)).toFixed(0)}ms`;
    metricCompress.textContent = `${(summary.time_compress || 0).toFixed(0)}ms`;
    metricTotal.textContent = `${(summary.total_time_ms || 0).toFixed(0)}ms`;

    // Enable edit mask button
    editMaskBtn.classList.remove('btn-disabled');
    editMaskBtn.onclick = () => {
        sessionStorage.setItem('edit_mask_request_id', entry.request_id);
        window.location.href = 'edit-mask.php';
    };

    // Update sidebar selection
    document.querySelectorAll('.result-item').forEach((el, i) => {
        el.classList.toggle('active', i === idx);
    });

    // Update image counter to show current selection index (1-based) / total images
    imageCount.textContent = idx + 1;
}

// ──────── Format Bytes ──────────────────────────────────────
function formatBytes(bytes) {
    if (bytes === 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    return (bytes / Math.pow(1024, i)).toFixed(2) + ' ' + units[i];
}

// ──────── ROI Toggle ─────────────────────────────────────────
roiToggle.addEventListener('change', () => {
    showROIBoxes = roiToggle.checked;
    selectImage(selectedIndex);  // Refresh with boxes on/off
});

// ──────── Zoom Controls ──────────────────────────────────────
zoomIn.addEventListener('click', () => {
    currentZoom = Math.min(currentZoom + 0.25, 5);
    applyZoom();
});
zoomOut.addEventListener('click', () => {
    // Minimum zoom is 1.0 (fit to view) — never zoom out smaller
    currentZoom = Math.max(currentZoom - 0.25, 1);
    applyZoom();
});

function applyZoom() {
    zoomVal.textContent = `${Math.round(currentZoom * 100)}%`;

    const containerW = compContainer.offsetWidth;
    const containerH = compContainer.offsetHeight;

    if (currentZoom > 1) {
        // Physically resize the inner container so the scroll container
        // can reach every corner of the zoomed image.
        comparisonInner.style.width  = (containerW * currentZoom) + 'px';
        comparisonInner.style.height = (containerH * currentZoom) + 'px';
        scrollContainer.style.overflow = 'auto';
    } else {
        // Reset to full-fit (no scrolling needed)
        comparisonInner.style.width  = '';
        comparisonInner.style.height = '';
        scrollContainer.style.overflow = 'hidden';
        scrollContainer.scrollLeft = 0;
        scrollContainer.scrollTop  = 0;
    }

    // Re-align slider clip to match handle after size change
    updateSliderClip();
}

// ──────── Comparison Slider ──────────────────────────────────
// The slider-handle is a direct child of compContainer (outside the
// scroll/zoom area), so drag coordinates are relative to compContainer.
// updateSliderClip() maps the handle position + scroll offset into the
// clip-path percentage of modifiedImg (which is inside comparisonInner).
let isDragging = false;

/**
 * Recompute and apply the clip-path on modifiedImg so the visible
 * split always lines up with the slider handle, even while zoomed or scrolled.
 */
function updateSliderClip() {
    const containerW = compContainer.offsetWidth;
    const innerW     = comparisonInner.offsetWidth || containerW;
    const scrollLeft = scrollContainer.scrollLeft;

    // Handle position as a fraction of the outer container
    const handlePct = parseFloat(sliderHandle.style.left) || 50;

    // Convert: handle visual x (pixels from container-left)
    //          → position inside comparisonInner (pixels from inner-left)
    //          → fraction of inner width
    const handlePx  = (handlePct / 100) * containerW;
    const clipPx    = handlePx + scrollLeft;
    const clipPct   = Math.max(0, Math.min(100, (clipPx / innerW) * 100));

    modifiedImg.style.clipPath = `inset(0 0 0 ${clipPct}%)`;
}

// Re-sync clip whenever the user scrolls (zoomed-in pan)
scrollContainer.addEventListener('scroll', updateSliderClip);

sliderHandle.addEventListener('mousedown', startDrag);
sliderHandle.addEventListener('touchstart', startDrag, { passive: false });

function startDrag(e) {
    e.preventDefault();
    isDragging = true;
    document.addEventListener('mousemove', onDrag);
    document.addEventListener('mouseup', stopDrag);
    document.addEventListener('touchmove', onDrag, { passive: false });
    document.addEventListener('touchend', stopDrag);
}

function onDrag(e) {
    if (!isDragging) return;
    e.preventDefault();
    const rect = compContainer.getBoundingClientRect();
    const x = (e.clientX || e.touches[0].clientX) - rect.left;
    const pct = Math.max(0, Math.min(100, (x / rect.width) * 100));

    sliderHandle.style.left = pct + '%';
    updateSliderClip();
}

function stopDrag() {
    isDragging = false;
    document.removeEventListener('mousemove', onDrag);
    document.removeEventListener('mouseup', stopDrag);
    document.removeEventListener('touchmove', onDrag);
    document.removeEventListener('touchend', stopDrag);
}

// ──────── Download Button ────────────────────────────────────
function downloadImage(idx) {
    const entry = allResults[idx];
    if (!entry || !entry.result_data?.images?.compressed_base64) return;

    const result = entry.result_data;
    const format = result.images.compressed_format || 'jpg';
    const mimeMap = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', heic: 'image/heic', webp: 'image/webp' };
    const mime = mimeMap[format] || 'image/jpeg';
    const ext = format === 'jpeg' ? 'jpg' : format;

    const b64 = result.images.compressed_base64;
    const byteString = atob(b64);
    const ab = new ArrayBuffer(byteString.length);
    const ia = new Uint8Array(ab);
    for (let i = 0; i < byteString.length; i++) ia[i] = byteString.charCodeAt(i);

    const blob = new Blob([ab], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = entry.filename.replace(/\.[^.]+$/, '') + '_compressed.' + ext;
    a.click();
    URL.revokeObjectURL(url);
}

async function downloadAll() {
    const completed = allResults.filter(r => r.status === 'completed');
    if (completed.length === 0) return;

    // Sequential download to avoid browser blocking multiple simultaneous downloads
    for (let i = 0; i < allResults.length; i++) {
        if (allResults[i].status === 'completed') {
            downloadImage(i);
            // Small delay to help browser handle multiple prompts
            await new Promise(r => setTimeout(r, 300));
        }
    }
}

// Update CTA button text and functionality
if (downloadBtn) {
    downloadBtn.innerHTML = `<img src="assets/icons/download.svg" width="16"> Download All Images`;
    downloadBtn.addEventListener('click', downloadAll);
}
