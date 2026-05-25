/**
 * processing.js — Single-image processing page logic.
 *
 * Flow:
 *  1. Read the first file from IndexedDB (currentRequestId → file_<id>)
 *  2. Open SSE connection to /api/v1/compress-sse
 *  3. Update progress ring, steps, and live analytics
 *  4. On complete: store result in batch_queue → redirect to results.php
 */

const API_BASE = 'http://localhost:8000';

// ──────── Session & Request ID ────────────────────────────────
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
const progressCircle = document.getElementById('progressCircle');
const percentageText = document.getElementById('percentageText');
const statusText = document.getElementById('statusText');
const timerDisplay = document.getElementById('timer');
const objectsDisplay = document.getElementById('objects');
const abortBtn = document.getElementById('abortBtn');
const abortModal = document.getElementById('abortModal');
const cancelAbort = document.getElementById('cancelAbort');
const confirmAbort = document.getElementById('confirmAbort');

const CIRCUMFERENCE = 2 * Math.PI * 85;

// ──────── Timer ──────────────────────────────────────────────
let timerStart = Date.now();
let timerInterval = setInterval(() => {
    const elapsed = Math.floor((Date.now() - timerStart) / 1000);
    const mins = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const secs = String(elapsed % 60).padStart(2, '0');
    timerDisplay.textContent = `${mins}:${secs}`;
}, 1000);

// ──────── Step Tracking ──────────────────────────────────────
const STEPS = ['step1', 'step2', 'step3', 'step4'];
const STAGE_MAP = { input: 0, detection: 1, decision: 2, compression: 3, complete: 3 };

function setActiveStep(idx) {
    STEPS.forEach((id, i) => {
        const el = document.getElementById(id);
        el.classList.remove('active', 'completed', 'pending');
        if (i < idx) el.classList.add('completed');
        else if (i === idx) el.classList.add('active');
        else el.classList.add('pending');
    });
}

function setProgress(pct) {
    const offset = CIRCUMFERENCE - (pct / 100) * CIRCUMFERENCE;
    progressCircle.style.strokeDashoffset = offset;
    percentageText.textContent = `${Math.round(pct)}%`;
}

// ──────── Abort ──────────────────────────────────────────────
let currentRequestId = null;
let isPaused = false;

abortBtn.addEventListener('click', async () => {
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

cancelAbort.addEventListener('click', async () => {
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

confirmAbort.addEventListener('click', async (e) => {
    e.preventDefault();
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
    clearInterval(timerInterval);
    window.location.href = 'index.php';
});

// ──────── SSE Event Parser ───────────────────────────────────
/**
 * Robust SSE line parser that handles chunked data correctly.
 * Accumulates lines and dispatches events when a blank line is found,
 * including any trailing event after the stream ends.
 */
function parseSSEStream(text, pendingEvent, callback) {
    const lines = text.split('\n');

    for (const line of lines) {
        if (line.startsWith('event: ')) {
            pendingEvent.type = line.slice(7).trim();
        } else if (line.startsWith('data: ')) {
            pendingEvent.data = line.slice(6).trim();
        } else if (line.trim() === '' && pendingEvent.type && pendingEvent.data) {
            // Blank line = end of event
            callback(pendingEvent.type, pendingEvent.data);
            pendingEvent.type = '';
            pendingEvent.data = '';
        }
    }

    return pendingEvent;
}

// ──────── Main Processing Flow ──────────────────────────────
(async function startProcessing() {
    try {
        // 1. Get the current request ID
        currentRequestId = await idbGet('files', 'currentRequestId');
        if (!currentRequestId) {
            statusText.textContent = 'ERROR: NO FILE';
            return;
        }

        // 2. Get the file data
        const fileData = await idbGet('files', `file_${currentRequestId}`);
        if (!fileData) {
            statusText.textContent = 'ERROR: FILE NOT FOUND';
            return;
        }

        // 3. Get settings
        const settings = await idbGet('files', 'settings') || {};

        // 4. Build FormData
        const formData = new FormData();
        const blob = new Blob([fileData.data], { type: fileData.type || 'image/jpeg' });
        formData.append('file', blob, fileData.name);
        formData.append('request_id', currentRequestId);
        formData.append('session_id', SESSION_ID);
        formData.append('manual_mode', settings.manual_mode ? 'true' : 'false');
        if (settings.manual_mode) {
            formData.append('roi_quality', String(settings.roi_quality || 90));
            formData.append('bg_quality', String(settings.bg_quality || 70));
        }
        formData.append('output_format', settings.output_format || 'source');
        formData.append('enable_aiwqs', settings.enable_aiwqs ? 'true' : 'false');
        formData.append('enable_fat_tbp', settings.enable_fat_tbp ? 'true' : 'false');

        // Check if there's a mask for reprocessing
        const maskData = await idbGet('files', `mask_${currentRequestId}`);
        if (maskData) {
            formData.append('mask_base64', maskData.mask_base64);
            formData.append('skip_detection', maskData.skip_detection ? 'true' : 'false');
            if (maskData.roi_quality !== undefined) {
                formData.append('manual_mode', 'true');
                formData.append('roi_quality', String(maskData.roi_quality));
                formData.append('bg_quality', String(maskData.bg_quality));
            }
        }

        // 5. Open SSE connection
        const response = await fetch(`${API_BASE}/api/v1/compress-sse`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errText = await response.text().catch(() => 'Unknown error');
            console.error('Server error:', response.status, errText);
            statusText.textContent = `ERROR: SERVER ${response.status}`;
            return;
        }

        // 6. Read SSE stream with robust parser
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        const pendingEvent = { type: '', data: '' };

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            // Parse complete lines only; keep incomplete last line in buffer
            const lastNewline = buffer.lastIndexOf('\n');
            if (lastNewline === -1) continue; // No complete lines yet

            const completeText = buffer.substring(0, lastNewline + 1);
            buffer = buffer.substring(lastNewline + 1);

            parseSSEStream(completeText, pendingEvent, handleSSEEvent);
        }

        // Process any remaining data in the buffer after stream ends
        if (buffer.trim()) {
            parseSSEStream(buffer + '\n\n', pendingEvent, handleSSEEvent);
        }
        // Also flush any pending event that wasn't terminated by a blank line
        if (pendingEvent.type && pendingEvent.data) {
            handleSSEEvent(pendingEvent.type, pendingEvent.data);
        }

    } catch (err) {
        console.error('Processing error:', err);
        statusText.textContent = 'ERROR: ' + err.message;
    }
})();

function handleSSEEvent(type, rawData) {
    let data;
    try { data = JSON.parse(rawData); } catch { return; }

    switch (type) {
        case 'progress':
            setProgress(data.percentage);
            statusText.textContent = data.status_text || '';
            if (data.stage && STAGE_MAP[data.stage] !== undefined) {
                setActiveStep(STAGE_MAP[data.stage]);
            }
            break;

        case 'detection_done':
            objectsDisplay.textContent = data.objects_detected || 0;
            break;

        case 'quality_estimated':
            console.log('Estimated quality:', data.estimated_quality);
            break;

        case 'error':
            statusText.textContent = 'ERROR';
            percentageText.textContent = '!';
            clearInterval(timerInterval);
            alert(data.detail || 'Processing failed');
            break;

        case 'complete':
            handleComplete(data);
            break;
    }
}

async function handleComplete(result) {
    clearInterval(timerInterval);
    setProgress(100);
    statusText.textContent = 'COMPLETE';
    setActiveStep(4);

    // Store result in batch_queue
    try {
        let batch = await idbGet('batch_queue', SESSION_ID);
        if (!batch) {
            // If no batch entry exists (e.g. direct processing), create one with completed status
            batch = {
                session_id: SESSION_ID,
                total: 1,
                processed: 1,
                results: [{
                    request_id: currentRequestId,
                    filename: result.summary?.original_filename || 'image',
                    status: 'completed',
                    result_data: result
                }],
                created_at: new Date().toISOString()
            };
        } else {
            // Update the matching result entry
            const entry = batch.results.find(r => r.request_id === currentRequestId);
            if (entry) {
                entry.status = 'completed';
                entry.result_data = result;
            } else {
                batch.results.push({
                    request_id: currentRequestId,
                    filename: result.summary?.original_filename || 'image',
                    status: 'completed',
                    result_data: result
                });
            }
            batch.processed = batch.results.filter(r => r.status === 'completed').length;
        }

        await idbPut('batch_queue', SESSION_ID, batch);

        // Also store for backward compatibility
        await idbPut('results', 'latestResults', result);
    } catch (err) {
        console.error('Failed to store results:', err);
    }

    // Redirect to results
    setTimeout(() => {
        window.location.href = 'results.php';
    }, 800);
}
