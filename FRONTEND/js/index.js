/**
 * index.js — Front-page logic for the Adaptive ROI Compressor.
 * 
 * Handles:
 *  - Image upload validation & preview (single + multi)
 *  - Fetch /api/v1/settings to grey-out unavailable toggles
 *  - Manual quality control toggle w/ defaults (fg=90, bg=70)
 *  - Start Compression: store file(s) + settings → redirect to processing.php or processing-batch.php
 *  - IndexedDB batch_queue for multi-image processing
 *  - Session ID management for user isolation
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

// ──────── IndexedDB helpers (to share data across pages) ──────
const IDB_NAME = 'ROICompressorDB';
const IDB_VERSION = 3;  // Bumped for batch_queue store

function openDB() {
    return new Promise((resolve, reject) => {
        const req = indexedDB.open(IDB_NAME, IDB_VERSION);
        req.onupgradeneeded = e => {
            const db = e.target.result;
            if (!db.objectStoreNames.contains('files'))
                db.createObjectStore('files');
            if (!db.objectStoreNames.contains('results'))
                db.createObjectStore('results');
            if (!db.objectStoreNames.contains('batch_queue'))
                db.createObjectStore('batch_queue');
        };
        req.onsuccess = e => resolve(e.target.result);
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

async function idbGet(storeName, key) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, 'readonly');
        const req = tx.objectStore(storeName).get(key);
        req.onsuccess = () => resolve(req.result);
        req.onerror = e => reject(e.target.error);
    });
}

async function idbDelete(storeName, key) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, 'readwrite');
        tx.objectStore(storeName).delete(key);
        tx.oncomplete = () => resolve();
        tx.onerror = e => reject(e.target.error);
    });
}

// ──────── DOM refs ──────────────────────────────────────────
const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const queueList = document.getElementById('queueList');
const queueCount = document.getElementById('queueCount');
const startBtn = document.getElementById('startBtn');
const manualToggle = document.getElementById('manualToggle');
const sliderGroup = document.getElementById('sliderGroup');
const fgSlider = document.getElementById('fgSlider');
const bgSlider = document.getElementById('bgSlider');
const fgValue = document.getElementById('fgValue');
const bgValue = document.getElementById('bgValue');
const outputFormat = document.getElementById('outputFormat');
const aiwqsRow = document.getElementById('aiwqsRow');
const aiwqsToggle = document.getElementById('aiwqsToggle');
const fatTbpRow = document.getElementById('fatTbpRow');
const fatTbpToggle = document.getElementById('fatTbpToggle');

// ──────── State ────────────────────────────────────────────────
let fileQueue = [];  // Array of File objects
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/heic', 'image/heif'];
const ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.heic', '.heif'];
const MAX_FILE_SIZE_MB = 50;

// ──────── Settings fetch ──────────────────────────────────────
async function loadSettings() {
    try {
        const res = await fetch(`${API_BASE}/api/v1/settings`);
        const data = await res.json();

        // Show/hide rows based on backend availability
        // but still show them (just disabled) so user knows they exist
        if (aiwqsRow) {
            aiwqsRow.style.display = 'block';
            if (!data.aiwqs_available) {
                aiwqsToggle.disabled = true;
                aiwqsRow.style.opacity = '0.5';
                aiwqsRow.title = 'Not available on this server';
            }
        }
        if (fatTbpRow) {
            fatTbpRow.style.display = 'block';
            if (!data.fat_tbp_available) {
                fatTbpToggle.disabled = true;
                fatTbpRow.style.opacity = '0.5';
                fatTbpRow.title = 'Not available on this server';
            }
        }
    } catch (err) {
        console.warn('Failed to fetch settings:', err);
        // Keep toggles visible when backend is unavailable
        if (aiwqsRow) aiwqsRow.style.display = 'block';
        if (fatTbpRow) fatTbpRow.style.display = 'block';
    }
}
loadSettings();

// ──────── Upload Zone ─────────────────────────────────────────
uploadZone.addEventListener('click', () => fileInput.click());
fileInput.setAttribute('multiple', 'true');  // Enable multi-file select

uploadZone.addEventListener('dragover', e => {
    e.preventDefault();
    uploadZone.style.borderColor = 'var(--accent)';
});
uploadZone.addEventListener('dragleave', () => {
    uploadZone.style.borderColor = 'var(--border)';
});
uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.style.borderColor = 'var(--border)';
    handleFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', e => {
    handleFiles(e.target.files);
    // Reset so the same file can be re-selected after removal
    fileInput.value = '';
});

function handleFiles(files) {
    for (const file of files) {
        const ext = '.' + file.name.split('.').pop().toLowerCase();
        const valid = ALLOWED_TYPES.includes(file.type) || ALLOWED_EXTENSIONS.includes(ext);
        if (!valid) {
            alert(`Unsupported file type: ${file.name}`);
            continue;
        }
        if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
            alert(`File too large (max ${MAX_FILE_SIZE_MB}MB): ${file.name}`);
            continue;
        }
        fileQueue.push(file);
    }
    updateUI();
}

// ──────── UI Updates ──────────────────────────────────────────
function updateUI() {
    queueCount.textContent = `${fileQueue.length} File${fileQueue.length !== 1 ? 's' : ''}`;

    if (fileQueue.length === 0) {
        queueList.innerHTML = '<p style="color:var(--text-muted);font-size:0.85rem;text-align:center;padding:1rem 0;">No files in queue</p>';
        startBtn.classList.add('btn-disabled');
        uploadZone.innerHTML = `
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#00ff66" stroke-width="1.5">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                <polyline points="17 8 12 3 7 8"/>
                <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
            <p style="margin-top:0.5rem;font-weight:500">Drag & Drop or Click to Upload</p>
            <p style="font-size:0.8rem;color:var(--text-muted)">Supports JPG, PNG, HEIC</p>
        `;
    } else {
        startBtn.classList.remove('btn-disabled');

        // Show preview of first image
        const firstFile = fileQueue[0];
        if (firstFile.type.startsWith('image/') && !firstFile.name.match(/\.(heic|heif)$/i)) {
            const reader = new FileReader();
            reader.onload = e => {
                uploadZone.innerHTML = `<img src="${e.target.result}" style="max-width:100%;max-height:100%;object-fit:contain;">`;
            };
            reader.readAsDataURL(firstFile);
        } else {
            uploadZone.innerHTML = `
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#00ff66" stroke-width="1.5">
                    <rect x="3" y="3" width="18" height="18" rx="2"/>
                    <circle cx="8.5" cy="8.5" r="1.5"/>
                    <polyline points="21 15 16 10 5 21"/>
                </svg>
                <p style="margin-top:0.5rem;font-weight:500">${firstFile.name}</p>
                <p style="font-size:0.8rem;color:var(--text-muted)">${(firstFile.size / 1024 / 1024).toFixed(2)} MB</p>
            `;
        }

        // Build queue list
        queueList.innerHTML = fileQueue.map((f, i) => `
            <div style="display:flex;justify-content:space-between;align-items:center;padding:0.35rem 0.5rem;border-bottom:1px solid var(--border);">
                <span class="text-sm" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${f.name}</span>
                <span class="text-xs text-muted" style="margin-left:8px;">${(f.size / 1024).toFixed(1)} KB</span>
                <button onclick="removeFile(${i})" style="background:none;border:none;color:var(--danger);cursor:pointer;margin-left:8px;font-size:1.1rem;">&times;</button>
            </div>
        `).join('');
    }
}

window.removeFile = function (index) {
    fileQueue.splice(index, 1);
    updateUI();
};

updateUI();

// ──────── Manual Quality Toggle ──────────────────────────────
manualToggle.addEventListener('change', () => {
    sliderGroup.style.display = manualToggle.checked ? 'block' : 'none';
});
fgSlider.addEventListener('input', () => fgValue.textContent = fgSlider.value + '%');
bgSlider.addEventListener('input', () => bgValue.textContent = bgSlider.value + '%');

// ──────── Start Compression ──────────────────────────────────
startBtn.addEventListener('click', async () => {
    if (startBtn.classList.contains('btn-disabled') || fileQueue.length === 0) return;
    startBtn.classList.add('btn-disabled');
    startBtn.textContent = 'Preparing…';

    try {
        // Gather settings
        const settings = {
            manual_mode: manualToggle.checked,
            roi_quality: parseInt(fgSlider.value, 10),
            bg_quality: parseInt(bgSlider.value, 10),
            output_format: outputFormat ? outputFormat.value : 'source',
            enable_aiwqs: aiwqsToggle ? aiwqsToggle.checked : false,
            enable_fat_tbp: fatTbpToggle ? fatTbpToggle.checked : false,
            session_id: SESSION_ID,
        };

        // Store settings
        await idbPut('files', 'settings', settings);

        // Build batch queue entry
        const batchEntry = {
            session_id: SESSION_ID,
            total: fileQueue.length,
            processed: 0,
            results: [],
            created_at: new Date().toISOString(),
        };

        // Store each file as an ArrayBuffer with a request_id
        for (let i = 0; i < fileQueue.length; i++) {
            const file = fileQueue[i];
            const requestId = crypto.randomUUID();
            const arrayBuf = await file.arrayBuffer();

            // Store file data
            await idbPut('files', `file_${requestId}`, {
                data: arrayBuf,
                name: file.name,
                type: file.type,
                size: file.size,
                request_id: requestId,
            });

            batchEntry.results.push({
                request_id: requestId,
                filename: file.name,
                status: 'queued',
                result_data: null,
            });
        }

        // Store batch queue
        await idbPut('batch_queue', SESSION_ID, batchEntry);

        // Also store first file for backward compatibility
        const firstRequestId = batchEntry.results[0].request_id;
        await idbPut('files', 'currentRequestId', firstRequestId);

        // Redirect based on number of files
        if (fileQueue.length > 1) {
            window.location.href = 'processing-batch.php';
        } else {
            window.location.href = 'processing.php';
        }
    } catch (err) {
        console.error('Failed to prepare files:', err);
        alert('Failed to prepare files for compression. Please try again.');
        startBtn.classList.remove('btn-disabled');
        startBtn.innerHTML = `
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <polygon points="5 3 19 12 5 21 5 3"/>
            </svg>
            Start Compression
        `;
    }
});
