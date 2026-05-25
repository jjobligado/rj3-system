/**
 * processing-batch.js — Batch processing page logic.
 *
 * Flow:
 *  1. Load batch_queue from IndexedDB
 *  2. Process images sequentially: send image → SSE complete → store result → next
 *  3. Show overall batch progress + current image progress
 *  4. "Skip to Results" navigates away; batch state persists in IDB
 *  5. "Abort Batch" sends abort for current request_id, clears remaining queue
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
const processedCountEl = document.getElementById('processedCount');
const totalCountEl = document.getElementById('totalCount');
const batchPercentEl = document.getElementById('batchPercent');
const batchBarFill = document.getElementById('batchBarFill');
const currentFilename = document.getElementById('currentFilename');
const currentBadge = document.getElementById('currentBadge');
const miniRingCircle = document.getElementById('miniRingCircle');
const miniRingText = document.getElementById('miniRingText');
const completedList = document.getElementById('completedList');

const abortBatchBtn = document.getElementById('abortBatchBtn');
const abortModal = document.getElementById('abortModal');
const confirmAbortBatch = document.getElementById('confirmAbortBatch');
const cancelAbortBatch = document.getElementById('cancelAbortBatch');

const MINI_CIRCUMFERENCE = 2 * Math.PI * 22;
const stageSteps = {
    sInput: document.getElementById('sInput'),
    sDetect: document.getElementById('sDetect'),
    sDecide: document.getElementById('sDecide'),
    sCompress: document.getElementById('sCompress'),
};
const STAGE_TO_STEP = {
    input: 'sInput',
    detection: 'sDetect',
    decision: 'sDecide',
    compression: 'sCompress',
    complete: 'sCompress',
};

// ──────── State ──────────────────────────────────────────────
let isAborted = false;
let isPaused = false;
let currentRequestId = null;

// ──────── Abort Handling ─────────────────────────────────────
abortBatchBtn.addEventListener('click', async () => {
    isPaused = true;
    abortModal.classList.add('show');
    // Signal backend to pause
    if (currentRequestId) {
        try {
            await fetch(`${API_BASE}/api/v1/pause`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ request_id: currentRequestId })
            });
        } catch (err) { console.warn('Pause failed:', err); }
    }
});

cancelAbortBatch.addEventListener('click', async () => {
    isPaused = false;
    abortModal.classList.remove('show');
    // Signal backend to resume
    if (currentRequestId) {
        try {
            await fetch(`${API_BASE}/api/v1/resume`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ request_id: currentRequestId })
            });
        } catch (err) { console.warn('Resume failed:', err); }
    }
});
confirmAbortBatch.addEventListener('click', async () => {
    isAborted = true;
    abortModal.classList.remove('show');

    // Abort current processing request
    if (currentRequestId) {
        try {
            await fetch(`${API_BASE}/api/v1/abort`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ request_id: currentRequestId })
            });
        } catch (err) {
            console.warn('Abort signal failed:', err);
        }
    }

    // Mark remaining items as skipped
    const batch = await idbGet('batch_queue', SESSION_ID);
    if (batch) {
        for (const r of batch.results) {
            if (r.status === 'queued' || r.status === 'processing') {
                r.status = 'skipped';
            }
        }
        await idbPut('batch_queue', SESSION_ID, batch);
    }

    window.location.href = 'results.php';
});



// ──────── UI Helpers ─────────────────────────────────────────
function updateBatchProgress(processed, total) {
    processedCountEl.textContent = processed;
    totalCountEl.textContent = total;
    const pct = total > 0 ? Math.round((processed / total) * 100) : 0;
    batchPercentEl.textContent = pct + '%';
    batchBarFill.style.width = pct + '%';
}

function setMiniRing(pct) {
    const offset = MINI_CIRCUMFERENCE - (pct / 100) * MINI_CIRCUMFERENCE;
    miniRingCircle.style.strokeDashoffset = offset;
    miniRingText.textContent = Math.round(pct) + '%';
}

function setStageActive(stage) {
    const stepId = STAGE_TO_STEP[stage];
    const order = ['sInput', 'sDetect', 'sDecide', 'sCompress'];
    const activeIdx = order.indexOf(stepId);

    for (let i = 0; i < order.length; i++) {
        const el = stageSteps[order[i]];
        el.classList.remove('active', 'completed');
        if (i < activeIdx) el.classList.add('completed');
        else if (i === activeIdx) el.classList.add('active');
    }
}

function addCompletedItem(filename, reduction) {
    const item = document.createElement('div');
    item.className = 'completed-item';
    item.innerHTML = `
        <div class="check-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="3">
                <polyline points="20 6 9 17 4 12"/>
            </svg>
        </div>
        <span class="completed-filename">${filename}</span>
        <span class="completed-reduction">-${reduction.toFixed(1)}%</span>
    `;
    completedList.prepend(item);
}

// ──────── Main Batch Processing Flow ─────────────────────────
(async function startBatch() {
    const batch = await idbGet('batch_queue', SESSION_ID);
    if (!batch || !batch.results) {
        currentFilename.textContent = 'No batch found';
        currentBadge.textContent = 'ERROR';
        return;
    }

    const settings = await idbGet('files', 'settings') || {};
    const total = batch.total;
    let processed = batch.processed || 0;

    updateBatchProgress(processed, total);

    // Show already-completed items
    for (const r of batch.results) {
        if (r.status === 'completed' && r.result_data) {
            addCompletedItem(r.filename, r.result_data.summary?.size_reduction_percent || 0);
        }
    }

    // Process queued items sequentially
    for (const entry of batch.results) {
        if (isAborted) break;
        if (entry.status !== 'queued') continue;

        currentRequestId = entry.request_id;
        currentFilename.textContent = entry.filename;
        currentBadge.textContent = 'PROCESSING';
        currentBadge.style.background = 'rgba(0,255,102,0.15)';
        setMiniRing(0);

        // Mark as processing in IDB
        entry.status = 'processing';
        await idbPut('batch_queue', SESSION_ID, batch);

        // Get file data
        const fileData = await idbGet('files', `file_${entry.request_id}`);
        if (!fileData) {
            entry.status = 'error';
            entry.result_data = { error: 'File not found in IndexedDB' };
            processed++;
            updateBatchProgress(processed, total);
            await idbPut('batch_queue', SESSION_ID, batch);
            continue;
        }

        // Build FormData
        const formData = new FormData();
        const blob = new Blob([fileData.data], { type: fileData.type || 'image/jpeg' });
        formData.append('file', blob, fileData.name);
        formData.append('request_id', entry.request_id);
        formData.append('session_id', SESSION_ID);
        formData.append('manual_mode', settings.manual_mode ? 'true' : 'false');
        if (settings.manual_mode) {
            formData.append('roi_quality', String(settings.roi_quality || 90));
            formData.append('bg_quality', String(settings.bg_quality || 70));
        }
        formData.append('output_format', settings.output_format || 'source');
        formData.append('enable_aiwqs', settings.enable_aiwqs ? 'true' : 'false');
        formData.append('enable_fat_tbp', settings.enable_fat_tbp ? 'true' : 'false');

        // Process via SSE
        try {
            const result = await processImageSSE(formData, entry.request_id);

            if (isAborted) break;

            if (result) {
                entry.status = 'completed';
                entry.result_data = result;
                addCompletedItem(entry.filename, result.summary?.size_reduction_percent || 0);
                
                // Only increment 'processed' on SUCCESS
                processed++;
                batch.processed = processed;
                updateBatchProgress(processed, total);
            } else {
                entry.status = 'error';
            }
        } catch (err) {
            console.error('Processing error for', entry.filename, err);
            entry.status = 'error';
            entry.result_data = { error: err.message };
        }

        await idbPut('batch_queue', SESSION_ID, batch);
    }

    // All done (or aborted)
    if (!isAborted) {
        currentFilename.textContent = 'All images processed!';
        currentBadge.textContent = 'DONE';
        currentBadge.style.background = 'rgba(0,255,102,0.2)';
        setMiniRing(100);

        // Auto-redirect after 1.5s
        setTimeout(() => {
            window.location.href = 'results.php';
        }, 1500);
    }
})();

/**
 * Process a single image via SSE and return the result data.
 * Returns a Promise that resolves with the complete event data.
 */
function processImageSSE(formData, requestId) {
    return new Promise(async (resolve, reject) => {
        try {
            const response = await fetch(`${API_BASE}/api/v1/compress-sse`, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                reject(new Error(`Server error: ${response.status}`));
                return;
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let eventType = '';
            let eventData = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop() || '';

                for (const line of lines) {
                    if (line.startsWith('event: ')) {
                        eventType = line.slice(7).trim();
                    } else if (line.startsWith('data: ')) {
                        eventData = line.slice(6).trim();
                    } else if (line.trim() === '' && eventType && eventData) {
                        let data;
                        try { data = JSON.parse(eventData); } catch { continue; }

                        switch (eventType) {
                            case 'progress':
                                setMiniRing(data.percentage || 0);
                                if (data.stage) setStageActive(data.stage);
                                break;
                            case 'error':
                                reject(new Error(data.detail || 'Processing failed'));
                                return;
                            case 'complete':
                                resolve(data);
                                return;
                        }

                        eventType = '';
                        eventData = '';
                    }
                }
            }

            // If we get here without a complete event
            resolve(null);
        } catch (err) {
            reject(err);
        }
    });
}
