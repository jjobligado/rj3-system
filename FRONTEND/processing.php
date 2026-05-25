<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Processing - Adaptive ROI Compressor</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link
        href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap"
        rel="stylesheet">
    <link rel="stylesheet" href="css/styles.css">
    <style>
        .process-center {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            flex: 1;
            height: 100%;
            width: 100%;
        }

        /* Circular Progress */
        .progress-circle {
            position: relative;
            width: 200px;
            height: 200px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 2rem;
        }

        .progress-ring__circle {
            transition: stroke-dashoffset 0.1s linear;
            transform: rotate(-90deg);
            transform-origin: 50% 50%;
        }

        .inner-text {
            text-align: center;
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
        }

        .inner-text h1 {
            font-size: 2.5rem;
            font-weight: 700;
            line-height: 1;
            font-variant-numeric: tabular-nums;
        }

        .inner-text span {
            color: var(--text-muted);
            letter-spacing: 1.5px;
            margin-top: 4px;
            display: block;
            font-size: 0.75rem;
        }

        /* Steps */
        .steps-container {
            display: flex;
            gap: 2rem;
            margin-bottom: 2rem;
            position: relative;
        }

        .steps-container::before {
            content: '';
            position: absolute;
            top: 16px;
            left: 0;
            right: 0;
            height: 2px;
            background: var(--bg-card-hover);
            z-index: 0;
        }

        .step {
            position: relative;
            z-index: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.4rem;
            width: 70px;
            text-align: center;
            transition: opacity 0.3s;
        }

        .step-icon {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: var(--bg-card);
            border: 2px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s;
        }

        .step-icon img {
            width: 14px;
        }

        /* Step States */
        .step.pending {
            opacity: 0.5;
        }

        .step.active {
            opacity: 1;
        }

        .step.active .step-icon {
            border-color: var(--accent);
            background: rgba(0, 255, 102, 0.1);
            box-shadow: 0 0 15px rgba(0, 255, 102, 0.2);
        }

        .step.completed {
            opacity: 1;
        }

        .step.completed .step-icon {
            background: var(--accent);
            border-color: var(--accent);
        }

        .step.completed .step-icon img {
            filter: brightness(0);
        }

        /* Analytics Box */
        .analytics-box {
            width: 100%;
            max-width: 450px;
            background: rgba(2, 32, 21, 0.5);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1.5rem;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem;
            margin-top: 0.75rem;
        }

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

        .modal {
            background: #0f0f0f;
            border: 1px solid #333;
            padding: 2rem;
            border-radius: 16px;
            width: 400px;
            text-align: center;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
        }

        @media (max-width: 600px) {
            .progress-circle {
                width: 160px;
                height: 160px;
            }

            .progress-ring {
                width: 160px;
                height: 160px;
            }

            .progress-ring circle {
                r: 70;
                cx: 80;
                cy: 80;
            }

            .inner-text h1 {
                font-size: 2rem;
            }

            .steps-container {
                gap: 0.5rem;
                flex-wrap: wrap;
                justify-content: center;
            }

            .steps-container::before {
                display: none;
            }

            .step {
                width: 60px;
            }

            .step-icon {
                width: 28px;
                height: 28px;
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
            <h2 style="margin-bottom: 1rem;">Processing</h2>

            <div class="progress-circle">
                <svg class="progress-ring" width="200" height="200">
                    <circle class="progress-ring__circle-bg" stroke="#063f2e" stroke-width="6" fill="transparent" r="85"
                        cx="100" cy="100" />
                    <circle class="progress-ring__circle" id="progressCircle" stroke="#00ff66" stroke-width="6"
                        stroke-linecap="round" fill="transparent" r="85" cx="100" cy="100"
                        style="stroke-dasharray: 534; stroke-dashoffset: 534;" />
                </svg>
                <div class="inner-text">
                    <h1 id="percentageText">0%</h1>
                    <span class="text-sm font-bold" id="statusText">INITIALIZING</span>
                </div>
            </div>

            <div class="steps-container">
                <div class="step active" id="step1">
                    <div class="step-icon"><img src="assets/icons/image.svg" width="14"></div>
                    <div class="text-xs font-bold">INPUT</div>
                </div>
                <div class="step pending" id="step2">
                    <div class="step-icon"><img src="assets/icons/upload.svg" width="14"></div>
                    <div class="text-xs font-bold">DETECTION</div>
                </div>
                <div class="step pending" id="step3">
                    <div class="step-icon"><img src="assets/icons/settings.svg" width="14"></div>
                    <div class="text-xs font-bold">DECISION</div>
                </div>
                <div class="step pending" id="step4">
                    <div class="step-icon"><img src="assets/icons/download.svg" width="14"></div>
                    <div class="text-xs font-bold">COMPRESSION</div>
                </div>
            </div>

            <div class="analytics-box">
                <div class="flex-between">
                    <div style="display:flex; gap:8px;">
                        <img src="assets/icons/analytics.svg" width="16">
                        <span class="text-sm font-bold">LIVE ANALYTICS</span>
                    </div>
                    <span class="text-xs status-connected" id="analyticsStatus">CONNECTED</span>
                </div>
                <div class="metric-grid">
                    <div>
                        <div class="text-xs text-muted">TIME ELAPSED</div>
                        <div class="font-mono text-main" style="font-size:1.5rem;" id="timer">00:00</div>
                    </div>
                    <div>
                        <div class="text-xs text-muted">OBJECTS DETECTED</div>
                        <div class="font-mono text-main" style="font-size:1.5rem;" id="objects">0</div>
                    </div>
                </div>
            </div>

            <button class="btn btn-danger-outline" id="abortBtn">
                <img src="assets/icons/cancel.svg" width="16"> ABORT PROCESS
            </button>
        </div>
    </main>

    <div class="modal-overlay" id="abortModal">
        <div class="modal">
            <div
                style="width:50px; height:50px; background:rgba(255, 51, 51, 0.1); border:1px solid var(--danger); border-radius:50%; margin:0 auto 1rem; display:flex; align-items:center; justify-content:center;">
                <img src="assets/icons/warning.svg" width="24">
            </div>
            <h3>Abort Process?</h3>
            <p class="text-muted text-sm" style="margin: 1rem 0 2rem;">Are you sure you want to stop? All progress will
                be lost and you will return to the upload screen.</p>
            <div class="flex-between" style="gap:1rem;">
                <button class="btn btn-danger-outline" style="flex:1;" id="confirmAbort">Yes, Abort</button>
                <button class="btn btn-primary" style="flex:1;" id="cancelAbort">Keep Processing</button>
            </div>
        </div>
    </div>

    <script src="js/processing.js"></script>

    <footer>
        <span>Demo Website</span><span style="margin: 0 10px;">•</span><span>v1.0</span>
    </footer>

</body>

</html>