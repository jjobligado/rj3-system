/**
 * dashboard.js — Live server dashboard polling & rendering.
 *
 * Polls GET /api/v1/dashboard every 2 seconds.
 * Renders: system status, semaphore slot grid, active jobs, and statistics.
 */

const API_BASE = 'http://localhost:8000';

// ──────── DOM Refs ────────────────────────────────────────────
const sysAlgorithm = document.getElementById('sysAlgorithm');
const sysImageMagick = document.getElementById('sysImageMagick');
const slotsActive = document.getElementById('slotsActive');
const slotsTotal = document.getElementById('slotsTotal');
const slotGrid = document.getElementById('slotGrid');
const statTotal = document.getElementById('statTotal');
const statAvgTime = document.getElementById('statAvgTime');
const statAvgSSIM = document.getElementById('statAvgSSIM');
const statAvgReduction = document.getElementById('statAvgReduction');
const jobsContainer = document.getElementById('jobsContainer');
const lastUpdate = document.getElementById('lastUpdate');

// ──────── Polling ────────────────────────────────────────────
async function fetchDashboard() {
    try {
        const res = await fetch(`${API_BASE}/api/v1/dashboard`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        renderDashboard(data);
        lastUpdate.textContent = new Date().toLocaleTimeString();
    } catch (err) {
        console.warn('Dashboard fetch failed:', err);
        lastUpdate.textContent = 'offline';
    }
}

function renderDashboard(data) {
    const sys = data.system || {};
    const stats = data.statistics || {};
    const jobs = data.active_jobs || [];
    const sem = sys.semaphore || {};

    // System status
    sysAlgorithm.textContent = sys.algorithm || '—';
    sysImageMagick.textContent = sys.imagemagick_version || '—';

    // Semaphore slots
    const total = sem.total || 0;
    const active = sem.active || 0;
    slotsActive.textContent = active;
    slotsTotal.textContent = total;

    slotGrid.innerHTML = '';
    for (let i = 0; i < total; i++) {
        const slot = document.createElement('div');
        slot.className = 'slot ' + (i < active ? 'active' : 'free');
        slot.textContent = i < active ? '●' : '○';
        slotGrid.appendChild(slot);
    }

    // Statistics
    statTotal.textContent = stats.total_processed || 0;
    statAvgTime.textContent = (stats.avg_processing_time_ms || 0).toFixed(0);
    statAvgSSIM.textContent = ((stats.avg_ssim || 0) * 100).toFixed(1) + '%';
    statAvgReduction.textContent = (stats.avg_reduction_percent || 0).toFixed(1) + '%';

    // Active jobs
    if (jobs.length === 0) {
        jobsContainer.innerHTML = '<div class="no-jobs-msg">No active jobs</div>';
    } else {
        let html = `<table class="jobs-table">
            <thead><tr>
                <th>REQUEST</th>
                <th>FILE</th>
                <th>STAGE</th>
                <th>ELAPSED</th>
            </tr></thead><tbody>`;

        for (const job of jobs) {
            const reqShort = (job.request_id || '').substring(0, 8) + '…';
            const filename = job.filename || '—';
            const stage = job.stage || 'unknown';
            const elapsed = job.elapsed_ms ? (job.elapsed_ms / 1000).toFixed(1) + 's' : '—';

            html += `<tr>
                <td class="font-mono text-muted" style="font-size:0.75rem;" title="${job.request_id}">${reqShort}</td>
                <td style="max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${filename}</td>
                <td><span class="stage-badge ${stage}">${stage.toUpperCase()}</span></td>
                <td class="font-mono">${elapsed}</td>
            </tr>`;
        }

        html += '</tbody></table>';
        jobsContainer.innerHTML = html;
    }
}

// Initial fetch + poll every 2 seconds
fetchDashboard();
setInterval(fetchDashboard, 2000);
