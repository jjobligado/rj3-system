<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Results - Adaptive ROI Compressor</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap"
        rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        /* Layout override for Results Page */
        .results-container {
            display: flex;
            gap: 1.5rem;
            height: 100%;
            min-height: 0;
            width: 100%;
        }

        .main-col {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 1rem;
            min-width: 0;
            min-height: 0;
        }

        /* Comparison View */
        .comparison-container {
            flex: 1;
            position: relative;
            background: #000;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border);
            min-height: 200px;
        }

        .comp-img {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            object-position: center;
        }

        .img-modified {
            clip-path: inset(0 0 0 50%);
        }

        .slider-handle {
            position: absolute;
            top: 0;
            bottom: 0;
            left: 50%;
            width: 2px;
            background: var(--accent);
            z-index: 10;
            cursor: col-resize;
        }

        .slider-circle {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 48px;
            height: 48px;
            background: var(--bg-dark);
            border: 2px solid var(--accent);
            border-radius: 50%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 10px;
            font-weight: bold;
            box-shadow: 0 0 20px rgba(0, 0, 0, 0.5);
        }

        /* Metrics Bar */
        .metrics-bar {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.25rem;
            display: flex;
            justify-content: space-between;
            flex-shrink: 0;
        }

        .metric-item h5 {
            color: var(--text-muted);
            font-size: 0.75rem;
            margin-bottom: 0.25rem;
        }

        .metric-item span {
            font-size: 1.25rem;
            font-weight: 600;
            font-family: monospace;
        }

        .metric-green {
            color: var(--accent);
        }

        /* Sidebar List */
        .result-list {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            overflow-y: auto;
            flex: 1;
            padding-right: 5px;
        }

        .result-item {
            padding: 0.75rem;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.03);
            display: flex;
            gap: 0.75rem;
            align-items: center;
            cursor: pointer;
            border: 1px solid transparent;
            transition: all 0.2s;
        }

        .result-item:hover {
            background: rgba(255, 255, 255, 0.05);
        }

        .result-item.active {
            background: rgba(0, 255, 102, 0.05);
            border-color: var(--accent);
        }

        .result-thumb {
            width: 40px;
            height: 40px;
            border-radius: 4px;
            object-fit: cover;
        }

        /* Comparison scroll/zoom support */
        .comparison-scroll-container {
            width: 100%;
            height: 100%;
            overflow: hidden;   /* JS sets to 'auto' when zoom > 1 */
            position: relative;
        }

        .comparison-inner {
            position: relative;
            width: 100%;
            height: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        /* Corner labels - fixed position, don't zoom */
        .corner-label {
            position: fixed;
            z-index: 10;
            background: rgba(0, 0, 0, 0.7);
            padding: 8px 12px;
            border-radius: 8px;
            backdrop-filter: blur(4px);
            pointer-events: none;
        }

        .corner-label.left {
            top: 155px;
            /* Below header + toolbar */
            left: calc(1.5rem + 20px);
            /* main padding + offset */
            border: 1px solid #333;
        }

        .corner-label.right {
            top: 155px;
            right: calc(320px + 1.5rem + 1.5rem + 20px);
            /* sidebar + gaps + offset */
            background: rgba(0, 20, 10, 0.8);
            border: 1px solid var(--accent-dim);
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
            <a href="dashboard.php" class="text-sm text-muted" style="text-decoration:none;">Dashboard</a>
        </nav>
    </header>

    <main>
        <div class="results-container">
            <div class="main-col">
                <div class="flex-between">
                    <h2>Compression Analysis</h2>
                    <div style="display: flex; gap: 12px; align-items: center;">

                        <label class="roi-toggle-container">
                            <span class="text-sm font-bold text-muted">ROI</span>
                            <div class="switch">
                                <input type="checkbox" id="roiToggle" checked>
                                <span class="slider"></span>
                            </div>
                        </label>

                        <div class="zoom-control">
                            <button class="zoom-btn" id="zoomOut"><img src="assets/icons/zoom-out.svg"
                                    width="16"></button>
                            <div class="zoom-val" id="zoomVal">100%</div>
                            <button class="zoom-btn" id="zoomIn"><img src="assets/icons/zoom-in.svg"
                                    width="16"></button>
                        </div>
                    </div>
                </div>

                <div class="comparison-container" id="compContainer">
                    <div class="comparison-scroll-container" id="scrollContainer">
                        <div class="comparison-inner" id="comparisonInner">
                            <img id="beforeImg" src="" class="comp-img">
                            <div class="comp-img img-modified" id="modifiedImg">
                                <img id="afterImg" src="" style="width:100%;height:100%;object-fit:contain;">
                            </div>
                        </div>
                    </div>

                    <!-- Slider sits outside the zoom container so it is never scaled -->
                    <div class="slider-handle" id="sliderHandle">
                        <div class="slider-circle">
                            <div style="font-size: 8px; color:var(--text-muted);">SSIM</div>
                            <div style="font-size: 12px;" id="ssimValue">—</div>
                        </div>
                    </div>

                    <!-- Fixed corner labels - outside zoom container -->
                    <div class="corner-label left">
                        <div class="text-xs font-bold text-muted">ORIGINAL</div>
                        <div class="font-bold" id="origSizeLabel">— MB</div>
                        <div class="text-xs text-muted" id="origResLabel">—</div>
                    </div>

                    <div class="corner-label right">
                        <div class="text-xs font-bold text-accent">OPTIMIZED</div>
                        <div class="font-bold" id="compSizeLabel">— KB <span class="text-accent"
                                id="compReductionLabel">—%</span></div>
                        <div class="text-xs text-muted" id="compFormatLabel">—</div>
                    </div>
                </div>

                <div style="display: flex; gap: 1rem; flex-shrink: 0;">
                    <button class="btn btn-outline btn-disabled" id="editMaskBtn"><img src="assets/icons/edit-mask.svg"
                            width="16"> Edit Mask</button>
                    <a href="index.php" class="btn btn-outline" style="margin-left: auto;"><img
                            src="assets/icons/new-upload.svg" width="16"> New Upload</a>
                </div>

                <div class="metrics-bar" id="metricsBar">
                    <div class="metric-item">
                        <h5>INPUT</h5>
                        <span id="metricInput">—ms</span>
                    </div>
                    <div class="metric-item">
                        <h5>DETECTION</h5>
                        <span id="metricDetect">—ms</span>
                    </div>
                    <div class="metric-item">
                        <h5>DECISION</h5>
                        <span id="metricDecide">—ms</span>
                    </div>
                    <div class="metric-item">
                        <h5>COMPRESSION</h5>
                        <span id="metricCompress">—ms</span>
                    </div>
                    <div class="metric-item">
                        <h5>TOTAL</h5>
                        <span class="metric-green" id="metricTotal">—ms</span>
                    </div>
                </div>
            </div>

            <aside class="sidebar card">
                <div class="flex-between" style="margin-bottom: 1rem;">
                    <h4>Images (<span id="imageCount">0</span>/<span id="imageTotal">1</span>)</h4>
                </div>

                <div class="result-list" id="resultList">
                    <!-- populated by JS -->
                </div>

                <button class="btn btn-primary" id="downloadBtn" style="margin-top: 1rem; width: 100%;">
                    <img src="assets/icons/download.svg" width="16"> Download Image
                </button>
            </aside>
        </div>
    </main>

    <script src="js/results.js"></script>

    <footer>
        <span>Demo Website</span><span style="margin: 0 10px;">•</span><span>v1.0</span>
    </footer>

</body>

</html>