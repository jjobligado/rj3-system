<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Adaptive ROI Compressor</title>
    <meta name="description" content="Adaptive ROI-based image compression with AI-powered object detection">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap"
        rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        /* ─── Page-specific layout ─── */
        .upload-zone {
            flex: 1;
            border: 2px dashed var(--border);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: border-color 0.3s;
            min-height: 200px;
            overflow: hidden;
        }

        .upload-zone:hover {
            border-color: var(--accent);
        }

        .queue-section {
            flex-shrink: 0;
        }

        .queue-header {
            margin-bottom: 0.75rem;
        }

        .queue-list {
            max-height: 120px;
            overflow-y: auto;
        }

        .settings-group {
            margin-bottom: 1rem;
        }

        .settings-group label {
            display: block;
            margin-bottom: 0.35rem;
            font-size: 0.85rem;
        }

        .settings-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.35rem 0;
        }

        .slider-group {
            margin-top: 0.5rem;
        }

        .slider-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: var(--text-muted);
            margin-top: 0.35rem;
        }
    </style>
</head>

<body>

    <!-- Header -->
    <header>
        <div class="logo-container">
            <img src="assets/logo/website_logo.png" alt="Logo" class="logo-icon">
            <span>Adaptive ROI Compressor</span>
        </div>
        <nav style="display:flex;gap:1.5rem;align-items:center;">
            <a href="index.php" class="text-sm text-accent" style="text-decoration:none;font-weight:600;">Upload</a>
            <a href="dashboard.php" class="text-sm text-muted" style="text-decoration:none;">Dashboard</a>
        </nav>
    </header>

    <!-- Main -->
    <main>
        <!-- Left: main upload area -->
        <div class="main-content">
            <!-- Upload zone card -->
            <div class="card" style="flex:1;overflow:hidden;">
                <div id="uploadZone" class="upload-zone">
                    <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#00ff66" stroke-width="1.5">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                        <polyline points="17 8 12 3 7 8" />
                        <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                    <p style="margin-top:0.5rem;font-weight:500">Drag & Drop or Click to Upload</p>
                    <p style="font-size:0.8rem;color:var(--text-muted)">Supports JPG, PNG, HEIC</p>
                </div>
                <input type="file" id="fileInput" accept=".jpg,.jpeg,.png,.heic,.heif" hidden>
            </div>

            <!-- Queue section -->
            <div class="card queue-section">
                <div class="queue-header flex-between">
                    <span class="font-bold text-sm">Processing Queue</span>
                    <span id="queueCount" class="text-xs text-muted">0 Files</span>
                </div>
                <div id="queueList" class="queue-list">
                    <p style="color:var(--text-muted);font-size:0.85rem;text-align:center;padding:1rem 0;">No files in
                        queue</p>
                </div>
            </div>
        </div>

        <!-- Right: sidebar -->
        <aside class="sidebar">
            <!-- Quick Settings -->
            <div class="card" style="flex:1;overflow-y:auto;">
                <h3 class="font-bold text-sm" style="margin-bottom:1rem;">Quick Settings</h3>

                <!-- Manual Quality Control -->
                <div class="settings-group">
                    <div class="settings-row">
                        <span class="text-sm">Manual Quality Control</span>
                        <label class="switch">
                            <input type="checkbox" id="manualToggle">
                            <span class="slider"></span>
                        </label>
                    </div>
                    <div id="sliderGroup" style="display:none;">
                        <div class="slider-group">
                            <div class="slider-label"><span>Foreground Quality</span><span id="fgValue">90%</span></div>
                            <input type="range" id="fgSlider" min="1" max="100" value="90">
                        </div>
                        <div class="slider-group">
                            <div class="slider-label"><span>Background Quality</span><span id="bgValue">70%</span></div>
                            <input type="range" id="bgSlider" min="1" max="100" value="70">
                        </div>
                    </div>
                </div>

                <!-- Optional Algorithms -->
                <div class="settings-group">
                    <label class="text-sm text-muted">Output Format</label>
                    <!-- 
                    <select id="outputFormat">
                        <option value="source">Same as source</option>
                        <option value="jpg">JPG</option>
                        <option value="png">PNG</option>
                        <option value="heic">HEIC</option>
                    </select>
                    -->
                </div>

                <!-- AIWQS -->
                <div class="settings-group" id="aiwqsRow">
                    <div class="settings-row">
                        <span class="text-sm">AIWQS Segmentation</span>
                        <label class="switch">
                            <input type="checkbox" id="aiwqsToggle">
                            <span class="slider"></span>
                        </label>
                    </div>
                </div>

                <!-- FAT-TBP -->
                <div class="settings-group" id="fatTbpRow">
                    <div class="settings-row">
                        <span class="text-sm">FAT-TBP</span>
                        <label class="switch">
                            <input type="checkbox" id="fatTbpToggle">
                            <span class="slider"></span>
                        </label>
                    </div>
                </div>
            </div>

            <!-- Start button -->
            <button id="startBtn" class="btn btn-primary btn-disabled" style="width:100%;padding:1rem;">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polygon points="5 3 19 12 5 21 5 3" />
                </svg>
                Start Compression
            </button>
        </aside>
    </main>

    <!-- Footer -->
    <footer>
        <span>Demo Website</span><span style="margin: 0 10px;">•</span><span>v1.0</span>
    </footer>

    <script src="js/index.js"></script>
</body>

</html>