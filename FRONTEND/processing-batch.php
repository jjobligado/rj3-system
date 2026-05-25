<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Batch Processing - Adaptive ROI Compressor</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        .process-center {
            display: flex; flex-direction: column; align-items: center; justify-content: flex-start;
            flex: 1; height: 100%; width: 100%; max-width: 600px; margin: 0 auto;
            overflow-y: auto; padding-top: 2rem;
        }

        /* Overall batch progress bar */
        .batch-progress-container {
            width: 100%; margin-bottom: 2rem;
        }
        .batch-progress-header {
            display: flex; justify-content: space-between; align-items: baseline;
            margin-bottom: 0.75rem;
        }
        .batch-count { font-size: 1.75rem; font-weight: 700; font-variant-numeric: tabular-nums; }
        .batch-count .accent { color: var(--accent); }
        .batch-bar-track {
            width: 100%; height: 8px; background: var(--bg-card-hover);
            border-radius: 4px; overflow: hidden;
        }
        .batch-bar-fill {
            height: 100%; background: var(--accent); border-radius: 4px;
            transition: width 0.4s ease;
        }

        /* Current image processing card */
        .current-image-card {
            width: 100%; background: var(--bg-card); border: 1px solid var(--border);
            border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;
        }
        .current-image-header {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 1rem;
        }
        .current-filename {
            font-weight: 600; font-size: 0.95rem;
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 70%;
        }
        .current-status-badge {
            font-size: 0.7rem; font-weight: 700; letter-spacing: 1px;
            padding: 4px 10px; border-radius: 20px;
            background: rgba(0,255,102,0.1); color: var(--accent); border: 1px solid var(--accent-dim);
        }

        /* Mini progress ring */
        .mini-progress {
            display: flex; align-items: center; gap: 1rem;
        }
        .mini-ring-container {
            position: relative; width: 56px; height: 56px; flex-shrink: 0;
        }
        .mini-ring-text {
            position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%);
            font-size: 0.75rem; font-weight: 700; font-variant-numeric: tabular-nums;
        }
        .mini-ring-circle {
            transition: stroke-dashoffset 0.15s linear;
            transform: rotate(-90deg); transform-origin: 50% 50%;
        }

        /* Steps mini */
        .steps-mini {
            display: flex; gap: 0.4rem; flex-wrap: wrap;
        }
        .step-mini {
            font-size: 0.7rem; font-weight: 600; padding: 3px 8px;
            border-radius: 4px; background: var(--bg-card-hover); color: var(--text-muted);
            transition: all 0.3s;
        }
        .step-mini.active { background: rgba(0,255,102,0.15); color: var(--accent); }
        .step-mini.completed { background: var(--accent); color: #000; }

        /* Completed images list */
        .completed-list {
            width: 100%; max-height: 180px; overflow-y: auto;
            margin-bottom: 1.5rem;
        }
        .completed-item {
            display: flex; align-items: center; gap: 0.75rem;
            padding: 0.5rem 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .completed-item .check-icon {
            width: 20px; height: 20px; border-radius: 50%;
            background: var(--accent); display: flex; align-items: center; justify-content: center;
            flex-shrink: 0;
        }
        .completed-item .check-icon svg { width: 12px; height: 12px; }
        .completed-filename { font-size: 0.85rem; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .completed-reduction { font-size: 0.8rem; color: var(--accent); font-weight: 600; }

        /* Action buttons row */
        .batch-actions {
            display: flex; gap: 1rem; width: 100%;
        }
        .batch-actions .btn { flex: 1; padding: 0.9rem; }
        /* Modal */
        .modal-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.8);
            backdrop-filter: blur(4px);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 999;
        }

        .modal-overlay.show {
            display: flex;
        }

        @media (max-width: 600px) {
            .process-center {
                padding: 1rem;
            }

            .batch-count {
                font-size: 1.25rem;
            }

            .current-image-card {
                padding: 1rem;
            }

            .mini-progress {
                flex-direction: column;
                align-items: flex-start;
                gap: 0.75rem;
            }

            .steps-mini {
                width: 100%;
                justify-content: flex-start;
            }

            .batch-actions {
                flex-direction: column;
            }

            .batch-actions .btn {
                width: 100%;
            }
        }
    </style>
</head>
<body>

<header>
    <div class="logo-container">
        <img src="assets/logo/website_logo.png" alt="Logo" class="logo-icon">
        <span>Adaptive ROI Compressor</span>
    </div>
</header>

<main>
    <div class="process-center">
        <h2 style="margin-bottom: 1.5rem;">Batch Processing</h2>

        <!-- Overall batch progress -->
        <div class="batch-progress-container">
            <div class="batch-progress-header">
                <div class="batch-count">
                    <span id="processedCount" class="accent">0</span>
                    <span class="text-muted" style="font-size:1rem;font-weight:400"> / </span>
                    <span id="totalCount">0</span>
                    <span class="text-muted" style="font-size:0.85rem;font-weight:400"> Images</span>
                </div>
                <span id="batchPercent" class="text-sm text-muted font-mono">0%</span>
            </div>
            <div class="batch-bar-track">
                <div class="batch-bar-fill" id="batchBarFill" style="width:0%"></div>
            </div>
        </div>

        <!-- Current image card -->
        <div class="current-image-card" id="currentCard">
            <div class="current-image-header">
                <div class="current-filename" id="currentFilename">Waiting...</div>
                <div class="current-status-badge" id="currentBadge">QUEUED</div>
            </div>
            <div class="mini-progress">
                <div class="mini-ring-container">
                    <svg width="56" height="56">
                        <circle stroke="#063f2e" stroke-width="4" fill="transparent" r="22" cx="28" cy="28"/>
                        <circle class="mini-ring-circle" id="miniRingCircle" stroke="#00ff66" stroke-width="4"
                                stroke-linecap="round" fill="transparent" r="22" cx="28" cy="28"
                                style="stroke-dasharray: 138.23; stroke-dashoffset: 138.23;"/>
                    </svg>
                    <div class="mini-ring-text" id="miniRingText">0%</div>
                </div>
                <div class="steps-mini" id="stepsMini">
                    <span class="step-mini" id="sInput">INPUT</span>
                    <span class="step-mini" id="sDetect">DETECT</span>
                    <span class="step-mini" id="sDecide">DECIDE</span>
                    <span class="step-mini" id="sCompress">COMPRESS</span>
                </div>
            </div>
        </div>

        <!-- Completed list -->
        <div class="completed-list" id="completedList"></div>

        <!-- Actions -->
        <div class="batch-actions">
            <button class="btn btn-danger-outline" id="abortBatchBtn">
                <img src="assets/icons/cancel.svg" width="16"> Abort Batch
            </button>
        </div>
    </div>
</main>

<!-- Abort Modal -->
<div class="modal-overlay" id="abortModal">
    <div class="modal" style="background:#0f0f0f;border:1px solid #333;padding:2rem;border-radius:16px;width:400px;text-align:center;box-shadow:0 20px 50px rgba(0,0,0,0.5);">
        <div style="width:50px;height:50px;background:rgba(255,51,51,0.1);border:1px solid var(--danger);border-radius:50%;margin:0 auto 1rem;display:flex;align-items:center;justify-content:center;">
            <img src="assets/icons/warning.svg" width="24">
        </div>
        <h3>Abort Batch?</h3>
        <p class="text-muted text-sm" style="margin:1rem 0 2rem;">This will stop the current image and skip all remaining images. Completed results will still be available.</p>
        <div class="flex-between" style="gap:1rem;">
            <button class="btn btn-danger-outline" style="flex:1;" id="confirmAbortBatch">Yes, Abort</button>
            <button class="btn btn-primary" style="flex:1;" id="cancelAbortBatch">Keep Processing</button>
        </div>
    </div>
</div>

<footer>
    <span>Demo Website</span><span style="margin:0 10px;">•</span><span>v1.0</span>
</footer>

<script src="js/processing-batch.js"></script>
</body>
</html>
