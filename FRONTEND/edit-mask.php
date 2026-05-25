<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Edit Mask - Adaptive ROI Compressor</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap"
        rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        /* Full height layout override */
        main {
            padding: 0;
            gap: 0;
            height: calc(100vh - 120px); /* 60px Header + 60px Bottom Bar */
            flex: none !important; /* Stop it from filling the whole screen */
        }

        .toolbar {
            width: 260px;
            background: var(--bg-card);
            border-right: 1px solid var(--border);
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            flex-shrink: 0;
            overflow-y: auto;
        }

        .canvas-area {
            flex: 1;
            background: #000;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            cursor: crosshair;
        }

        .roi-sidebar {
            width: 300px;
            background: var(--bg-card);
            border-left: 1px solid var(--border);
            padding: 1.5rem;
            flex-shrink: 0;
            display: flex;
            flex-direction: column;
            overflow-y: auto;
        }

        /* Tool Styles */
        .tool-btn {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0.85rem;
            border-radius: 8px;
            border: 1px solid #333;
            background: rgba(255, 255, 255, 0.05);
            cursor: pointer;
            margin-bottom: 0.5rem;
            transition: all 0.2s;
            color: var(--text-main);
        }

        .tool-btn:hover {
            background: rgba(255, 255, 255, 0.1);
        }

        .tool-btn.active {
            border-color: var(--accent);
            background: rgba(0, 255, 102, 0.1);
        }

        .color-box {
            width: 24px;
            height: 24px;
            border-radius: 4px;
        }

        /* Canvas Controls */
        .canvas-controls {
            position: absolute;
            bottom: 30px;
            left: 50%;
            transform: translateX(-50%);
            background: #111;
            padding: 0.5rem 1rem;
            border-radius: 30px;
            display: flex;
            gap: 1rem;
            border: 1px solid #333;
            align-items: center;
            z-index: 20;
        }

        /* Detected ROI list */
        .roi-item {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0.75rem;
            background: #111;
            border-radius: 8px;
            margin-bottom: 0.5rem;
            border: 1px solid #222;
        }

        /* Quality panel */
        .quality-panel {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            margin-top: 0.5rem;
        }

        .quality-panel.disabled {
            opacity: 0.4;
            pointer-events: none;
        }

        /* Brush preview */
        .brush-preview {
            position: fixed;
            pointer-events: none;
            z-index: 1000;
            border: 2px solid rgba(255, 255, 255, 0.6);
            border-radius: 50%;
            transform: translate(-50%, -50%);
            display: none;
        }

        /* Bottom bar */
        .bottom-bar {
            position: fixed;
            bottom: 0;
            width: 100%;
            height: 60px;
            border-top: 1px solid var(--border);
            background: var(--bg-dark);
            padding: 0 2rem;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 1rem;
            z-index: 100;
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
        <div class="toolbar">
            <!-- Drawing Tools -->
            <div>
                <h4 style="margin-bottom: 1rem;">Drawing Tools</h4>
                <div class="tool-group">
                    <div class="tool-btn active" id="paintInBtn" data-tool="paint-in">
                        <div class="color-box" style="background: #00ff66;"></div>
                        <span>Paint-in (ROI)</span>
                    </div>
                    <div class="tool-btn" id="paintOutBtn" data-tool="paint-out">
                        <div class="color-box" style="background: #ff0055;"></div>
                        <span>Paint-out (RONI)</span>
                    </div>
                </div>
            </div>

            <!-- Brush Size -->
            <div>
                <div class="flex-between" style="margin-bottom: 0.5rem;">
                    <span class="text-sm">Brush Size</span>
                    <span class="text-accent text-sm" id="brushSizeVal">32 px</span>
                </div>
                <input type="range" id="brushSizeInput" min="1" max="100" value="32"
                    style="width:100%; accent-color: var(--accent);">
                <div class="flex-between text-xs text-muted" style="margin-top:4px;">
                    <span>1px</span><span>100px</span>
                </div>
            </div>

            <!-- Opacity -->
            <div>
                <div class="flex-between" style="margin-bottom: 0.5rem;">
                    <span class="text-sm">Mask Opacity</span>
                    <span class="text-accent text-sm" id="opacityVal">50%</span>
                </div>
                <input type="range" id="opacityInput" min="0" max="100" value="50"
                    style="width:100%; accent-color: var(--accent);">
            </div>

            <!-- Quality Sliders -->
            <div>
                <div class="flex-between" style="margin-bottom: 0.5rem;">
                    <span class="text-sm font-bold">Manual Quality Override</span>
                    <label class="switch">
                        <input type="checkbox" id="manualQualityToggle">
                        <span class="slider"></span>
                    </label>
                </div>
                <div class="quality-panel disabled" id="qualityPanel">
                    <div style="margin-bottom: 0.75rem;">
                        <div class="flex-between text-xs text-muted" style="margin-bottom:4px;">
                            <span>ROI Quality</span>
                            <span id="roiQualityVal" class="text-accent">90%</span>
                        </div>
                        <input type="range" id="roiQualitySlider" min="1" max="100" value="90"
                            style="width:100%; accent-color: var(--accent);">
                    </div>
                    <div>
                        <div class="flex-between text-xs text-muted" style="margin-bottom:4px;">
                            <span>RONI Quality</span>
                            <span id="roniQualityVal" class="text-accent">70%</span>
                        </div>
                        <input type="range" id="roniQualitySlider" min="1" max="100" value="70"
                            style="width:100%; accent-color: var(--accent);">
                    </div>
                    <p class="text-xs text-muted" style="margin-top:8px;">⚡ ImageMagick-aware defaults adjust based on
                        detected source quality.</p>
                </div>
            </div>

            <!-- Protip -->
            <div style="margin-top: auto; margin-bottom: 4rem;">
                <div class="card" style="background: rgba(255,255,255,0.05); padding: 1rem;">
                    <div class="text-sm font-bold" style="display:flex; gap:8px;">
                        <img src="assets/icons/info.svg" width="16" onerror="this.style.display='none'"> Protip
                    </div>
                    <p class="text-xs text-muted" style="margin-top: 8px;">Use Paint-in to define high-quality ROI
                        regions. Paint-out marks areas for aggressive compression.</p>
                </div>
            </div>
        </div>

        <div class="canvas-area" id="canvasArea">
            <canvas id="imageCanvas" style="box-shadow: 0 0 50px rgba(0,0,0,0.5);"></canvas>
            <canvas id="maskCanvas"
                style="position:absolute; pointer-events:none;box-shadow: 0 0 50px rgba(0,0,0,0.5);"></canvas>
            <canvas id="drawCanvas" style="position:absolute;"></canvas>

            <div class="canvas-controls">
                <img src="assets/icons/zoom-out.svg" width="20" style="cursor:pointer; opacity:0.7;" id="canvasZoomOut">
                <span class="font-mono text-sm" style="min-width:40px; text-align:center;"
                    id="canvasZoomVal">100%</span>
                <img src="assets/icons/zoom-in.svg" width="20" style="cursor:pointer; opacity:0.7;" id="canvasZoomIn">
                <span style="border-left:1px solid #444; height: 16px; margin:0 5px;"></span>
                <span class="text-xs text-muted" id="cursorPos">0, 0</span>
            </div>
        </div>

        <div class="roi-sidebar">
            <div class="flex-between" style="margin-bottom: 1rem;">
                <h4>Detected ROIs</h4>
                <span class="text-xs" id="objectCountBadge"
                    style="background:var(--bg-card-hover); padding: 4px 8px; border-radius: 4px;">0 Objects</span>
            </div>

            <div id="roiList">
                <!-- Populated by JS -->
            </div>
        </div>
    </main>

    <!-- Brush preview circle -->
    <div class="brush-preview" id="brushPreview"></div>

    <!-- Bottom bar -->
    <div class="bottom-bar">
        <a href="results.php" class="btn text-muted" style="text-decoration:none;">Cancel</a>
        <button class="btn btn-primary" style="width: 200px;" id="applyBtn">Apply & Reprocess</button>
    </div>

    <script src="js/edit-mask.js"></script>
</body>

</html>