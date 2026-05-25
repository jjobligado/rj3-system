<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard - Adaptive ROI Compressor</title>
    <meta name="description" content="Live server dashboard for the Adaptive ROI Compression System">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap"
        rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        /* Dashboard grid layout */
        .dash-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.25rem;
            width: 100%;
        }

        .dash-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.25rem;
        }

        .dash-card.full-width {
            grid-column: 1 / -1;
        }

        .dash-card h3 {
            font-size: 0.85rem;
            letter-spacing: 1px;
            color: var(--text-muted);
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* System status items */
        .status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        }

        .status-row:last-child {
            border-bottom: none;
        }

        .status-label {
            font-size: 0.85rem;
            color: var(--text-muted);
        }

        .status-value {
            font-size: 0.9rem;
            font-weight: 600;
            font-family: 'Roboto Mono', monospace;
        }

        /* Semaphore slot grid */
        .slot-grid {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-top: 0.75rem;
        }

        .slot {
            width: 36px;
            height: 36px;
            border-radius: 8px;
            border: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.7rem;
            font-weight: 700;
            transition: all 0.3s;
        }

        .slot.free {
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-muted);
        }

        .slot.active {
            background: rgba(0, 255, 102, 0.15);
            border-color: var(--accent);
            color: var(--accent);
            animation: pulse 2s ease-in-out infinite;
        }

        @keyframes pulse {

            0%,
            100% {
                box-shadow: 0 0 0 0 rgba(0, 255, 102, 0);
            }

            50% {
                box-shadow: 0 0 12px 2px rgba(0, 255, 102, 0.3);
            }
        }

        /* Stats cards */
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            font-family: 'Roboto Mono', monospace;
            line-height: 1;
            margin-bottom: 4px;
        }

        .stat-label {
            font-size: 0.75rem;
            color: var(--text-muted);
            letter-spacing: 0.5px;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
        }

        .stat-item {
            padding: 1rem;
            background: rgba(255, 255, 255, 0.02);
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.04);
        }

        /* Active jobs table */
        .jobs-table {
            width: 100%;
            border-collapse: collapse;
        }

        .jobs-table th {
            text-align: left;
            font-size: 0.7rem;
            letter-spacing: 1px;
            color: var(--text-muted);
            padding: 0.5rem;
            border-bottom: 1px solid var(--border);
        }

        .jobs-table td {
            padding: 0.6rem 0.5rem;
            font-size: 0.85rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.03);
        }

        .stage-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.5px;
        }

        .stage-badge.detection {
            background: rgba(0, 155, 255, 0.15);
            color: #4dabff;
        }

        .stage-badge.decision {
            background: rgba(255, 200, 0, 0.15);
            color: #ffc800;
        }

        .stage-badge.compression {
            background: rgba(0, 255, 102, 0.15);
            color: var(--accent);
        }

        .stage-badge.input {
            background: rgba(255, 255, 255, 0.1);
            color: var(--text-muted);
        }

        .stage-badge.quality_estimation {
            background: rgba(180, 0, 255, 0.15);
            color: #c084fc;
        }

        /* Live indicator */
        .live-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent);
            animation: blink 1.5s ease-in-out infinite;
            display: inline-block;
        }

        @keyframes blink {

            0%,
            100% {
                opacity: 1;
            }

            50% {
                opacity: 0.3;
            }
        }

        .no-jobs-msg {
            text-align: center;
            padding: 2rem;
            color: var(--text-muted);
            font-size: 0.9rem;
        }
    </style>
</head>

<body>

    <header>
        <div class="logo-container">
            <img src="assets/logo/website_logo.png" alt="Logo" class="logo-icon">
            <span>Adaptive ROI Compressor</span>
        </div>
        <nav style="display:flex;gap:1.5rem;align-items:center;">
            <a href="index.php" class="text-sm text-muted" style="text-decoration:none;">Upload</a>
            <a href="dashboard.php" class="text-sm text-accent"
                style="text-decoration:none;font-weight:600;">Dashboard</a>
        </nav>
    </header>

    <main>
        <div style="width:100%;">
            <div class="flex-between" style="margin-bottom: 1.25rem;">
                <h2>Server Dashboard</h2>
                <div style="display:flex;align-items:center;gap:8px;">
                    <div class="live-dot"></div>
                    <span class="text-xs text-accent font-bold">LIVE</span>
                    <span class="text-xs text-muted" id="lastUpdate">—</span>
                </div>
            </div>

            <div class="dash-grid">

                <!-- System Status -->
                <div class="dash-card">
                    <h3>
                        <img src="assets/icons/settings.svg" width="16" onerror="this.style.display='none'">
                        SYSTEM STATUS
                    </h3>
                    <div class="status-row">
                        <span class="status-label">Algorithm</span>
                        <span class="status-value" id="sysAlgorithm">—</span>
                    </div>
                    <div class="status-row">
                        <span class="status-label">ImageMagick</span>
                        <span class="status-value" id="sysImageMagick" style="font-size:0.75rem;">—</span>
                    </div>
                </div>

                <!-- Semaphore Slots -->
                <div class="dash-card">
                    <h3>
                        <img src="assets/icons/analytics.svg" width="16" onerror="this.style.display='none'">
                        WORKER SLOTS
                    </h3>
                    <div class="status-row">
                        <span class="status-label">Active / Total</span>
                        <span class="status-value"><span id="slotsActive" class="text-accent">0</span> / <span
                                id="slotsTotal">0</span></span>
                    </div>
                    <div class="slot-grid" id="slotGrid">
                        <!-- JS -->
                    </div>
                </div>

                <!-- Statistics -->
                <div class="dash-card">
                    <h3>
                        <img src="assets/icons/upload.svg" width="16" onerror="this.style.display='none'">
                        STATISTICS
                    </h3>
                    <div class="stats-grid">
                        <div class="stat-item">
                            <div class="stat-value text-accent" id="statTotal">0</div>
                            <div class="stat-label">IMAGES PROCESSED</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" id="statAvgTime">0</div>
                            <div class="stat-label">AVG TIME (ms)</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" id="statAvgSSIM">0</div>
                            <div class="stat-label">AVG SSIM</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value" id="statAvgReduction">0</div>
                            <div class="stat-label">AVG REDUCTION (%)</div>
                        </div>
                    </div>
                </div>

                <!-- Live Processing -->
                <div class="dash-card">
                    <h3>
                        <div class="live-dot" style="margin-right:4px;"></div>
                        LIVE PROCESSING
                    </h3>
                    <div id="jobsContainer" style="overflow-x: auto; width: 100%;">
                        <div class="no-jobs-msg">No active jobs</div>
                    </div>
                </div>

            </div>
        </div>
    </main>

    <footer>
        <span>Demo Website</span><span style="margin:0 10px;">•</span><span>v1.0</span>
    </footer>

    <script src="js/dashboard.js"></script>
</body>

</html>