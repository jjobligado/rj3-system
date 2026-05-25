"""
Developer-Facing Configuration GUI for the ROI Compression System

Enhanced with:
- Algorithm Preset System (Set A / Set B / Custom)
- Adaptive algorithm-specific settings per tab
- Compatibility warnings for QuadTree + non-YOLO
- Run / Stop backend server button with process management
"""

from __future__ import annotations

import os
import sys
import signal
import socket
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


PROJECT_ROOT = Path(__file__).parent
CONFIG_DIR = PROJECT_ROOT / "backend" / "config"

# ── Preset Definitions ──────────────────────────────────────────────

PRESETS = {
    "set_a": {
        "label": "Set A (Current)",
        "segmentation_algorithm": "yolov11n",
        "decision_algorithm": "mlp",
        "ssim_algorithm": "ssim",
    },
    "set_b": {
        "label": "Set B",
        "segmentation_algorithm": "yolov8n",
        "decision_algorithm": "random_forest",
        "ssim_algorithm": "ms_ssim",
    },
}

SEGMENTATION_OPTIONS = ["yolov11n", "yolov8n"]
DECISION_OPTIONS = ["mlp", "random_forest"]
SSIM_OPTIONS = ["ssim", "ms_ssim"]

# Display labels
SEGMENTATION_LABELS = {"yolov11n": "YOLOv11n-seg", "yolov8n": "YOLOv8n-seg"}
DECISION_LABELS = {"mlp": "MLP (PyTorch)", "random_forest": "Random Forest (scikit-learn)"}
SSIM_LABELS = {"ssim": "SSIM (Standard)", "ms_ssim": "MS-SSIM (Multi-Scale)"}

# QuadTree compatibility
QUADTREE_COMPATIBLE = {"yolov11n", "yolov8n"}


def load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


class DevConfigGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ROI Compression System \u2014 Developer Configuration GUI")
        self.geometry("750x550")

        # ── Set window icon (use frontend website logo) ──
        logo_path = PROJECT_ROOT.parent / "FRONTEND" / "assets" / "logo" / "website_logo.png"
        if logo_path.exists():
            try:
                icon = tk.PhotoImage(file=str(logo_path))
                self.iconphoto(True, icon)
                self._icon_ref = icon  # prevent GC
            except Exception:
                pass

        # ── Apply dark theme matching the frontend ──
        self._apply_dark_theme()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Load configs
        self.detection_path = CONFIG_DIR / "detection_config.yaml"
        self.decision_path = CONFIG_DIR / "decision_config.yaml"
        self.compression_path = CONFIG_DIR / "compression_config.yaml"
        self.frontend_path = CONFIG_DIR / "frontend_config.yaml"

        self.detection_cfg = load_yaml(self.detection_path)
        self.decision_cfg = load_yaml(self.decision_path)
        self.compression_cfg = load_yaml(self.compression_path)
        self.frontend_cfg = load_yaml(self.frontend_path)

        # Load system config
        self.system_path = CONFIG_DIR / "system_config.yaml"
        self.system_cfg = load_yaml(self.system_path)

        # ── Server process tracking ──
        self._server_process: Optional[subprocess.Popen] = None
        self._server_port = 8000

        # Build tabs
        self._build_algorithm_tab()
        self._build_detection_tab()
        self._build_decision_tab()
        self._build_compression_tab()
        self._build_system_tab()
        self._build_frontend_tab()

        self._build_bottom_bar()

        # ── Track initial algorithm values for dirty detection ──
        self._initial_seg = self.detection_cfg.get("segmentation_algorithm", "yolov11n")
        self._initial_dec = self.decision_cfg.get("decision_algorithm", "mlp")
        self._initial_ssim = self.compression_cfg.get("ssim_algorithm", "ssim")

        # Bind change detection on algorithm combos
        self.custom_seg_combo.bind("<<ComboboxSelected>>", self._on_algo_combo_change)
        self.custom_dec_combo.bind("<<ComboboxSelected>>", self._on_algo_combo_change)
        self.custom_ssim_combo.bind("<<ComboboxSelected>>", self._on_algo_combo_change)

        # Start with Apply disabled (no changes yet)
        self._update_apply_button_state()

        # Handle window close — kill server if we spawned it
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ════════════════════════════════════════════════════════════════
    # Dark Theme (matches frontend CSS variables)
    # ════════════════════════════════════════════════════════════════

    def _apply_dark_theme(self) -> None:
        """Apply a dark-green theme that mirrors the frontend design."""
        BG_DARK = "#01120e"
        BG_CARD = "#022015"
        BG_HOVER = "#032b1d"
        ACCENT = "#00ff66"
        ACCENT_DIM = "#00cc52"
        TEXT_MAIN = "#ffffff"
        TEXT_MUTED = "#8aa39b"
        BORDER = "#063f2e"

        self.configure(bg=BG_DARK)

        style = ttk.Style(self)
        style.theme_use("clam")

        # General
        style.configure(".", background=BG_DARK, foreground=TEXT_MAIN,
                         bordercolor=BORDER, focuscolor=ACCENT,
                         fieldbackground=BG_CARD, font=("Inter", 9))

        # Frames
        style.configure("TFrame", background=BG_DARK)
        style.configure("TLabelframe", background=BG_DARK, foreground=ACCENT,
                         bordercolor=BORDER)
        style.configure("TLabelframe.Label", background=BG_DARK, foreground=ACCENT,
                         font=("Inter", 9, "bold"))

        # Labels
        style.configure("TLabel", background=BG_DARK, foreground=TEXT_MAIN)

        # Notebook (tabs)
        style.configure("TNotebook", background=BG_DARK, bordercolor=BORDER)
        style.configure("TNotebook.Tab", background=BG_CARD, foreground=TEXT_MUTED,
                         padding=[12, 6], bordercolor=BORDER)
        style.map("TNotebook.Tab",
                  background=[("selected", BG_HOVER), ("active", BG_HOVER)],
                  foreground=[("selected", ACCENT), ("active", TEXT_MAIN)])

        # Buttons
        style.configure("TButton", background=BG_CARD, foreground=TEXT_MAIN,
                         bordercolor=BORDER, padding=[10, 5],
                         font=("Inter", 9, "bold"))
        style.map("TButton",
                  background=[("active", ACCENT_DIM), ("pressed", ACCENT)],
                  foreground=[("active", BG_DARK), ("pressed", BG_DARK)])

        # Accent button style
        style.configure("Accent.TButton", background=ACCENT, foreground=BG_DARK,
                         bordercolor=ACCENT_DIM)
        style.map("Accent.TButton",
                  background=[("active", ACCENT_DIM), ("disabled", BG_CARD)])

        # Entry
        style.configure("TEntry", fieldbackground=BG_CARD, foreground=TEXT_MAIN,
                         bordercolor=BORDER, insertcolor=ACCENT)

        # Combobox
        style.configure("TCombobox", fieldbackground=BG_CARD, foreground=TEXT_MAIN,
                         bordercolor=BORDER, arrowcolor=ACCENT)
        style.map("TCombobox",
                  fieldbackground=[("readonly", BG_CARD)],
                  foreground=[("readonly", TEXT_MAIN)])
        self.option_add("*TCombobox*Listbox.background", BG_CARD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT_MAIN)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
        self.option_add("*TCombobox*Listbox.selectForeground", BG_DARK)

        # Checkbutton
        style.configure("TCheckbutton", background=BG_DARK, foreground=TEXT_MAIN)
        style.map("TCheckbutton",
                  background=[("active", BG_DARK)],
                  indicatorcolor=[("selected", ACCENT), ("!selected", BG_CARD)])

        # Scale (slider)
        style.configure("TScale", background=BG_DARK, troughcolor=BG_CARD,
                         bordercolor=BORDER)
        style.configure("Horizontal.TScale", background=BG_DARK)

        # Separator
        style.configure("TSeparator", background=BORDER)

        # Scrollbar
        style.configure("TScrollbar", background=BG_CARD, troughcolor=BG_DARK,
                         bordercolor=BORDER, arrowcolor=TEXT_MUTED)

    # ════════════════════════════════════════════════════════════════
    # Algorithm Preset Tab (NEW — first tab)
    # ════════════════════════════════════════════════════════════════

    def _build_algorithm_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Algorithms")

        row = 0

        ttk.Label(frame, text="Algorithm Configuration", font=("Arial", 12, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 5)
        )
        row += 1

        ttk.Label(frame, text="Select the algorithm for each pipeline stage.\n"
                              "Changes take effect after saving and restarting the backend.", font=("Arial", 9)).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 10)
        )
        row += 1

        # ── Custom dropdowns (always enabled) ──
        self.custom_seg_var = tk.StringVar(value=self.detection_cfg.get("segmentation_algorithm", "yolov11n"))
        self.custom_dec_var = tk.StringVar(value=self.decision_cfg.get("decision_algorithm", "mlp"))
        self.custom_ssim_var = tk.StringVar(value=self.compression_cfg.get("ssim_algorithm", "ssim"))

        ttk.Label(frame, text="Segmentation Algorithm").grid(row=row, column=0, sticky="w", padx=10, pady=4)
        self.custom_seg_combo = ttk.Combobox(
            frame, textvariable=self.custom_seg_var,
            values=[SEGMENTATION_LABELS.get(k, k) for k in SEGMENTATION_OPTIONS],
            state="readonly", width=30
        )
        self.custom_seg_combo.grid(row=row, column=1, sticky="w", padx=10, pady=4)
        self.custom_seg_combo.set(SEGMENTATION_LABELS.get(self.custom_seg_var.get(), self.custom_seg_var.get()))
        self.custom_seg_combo.bind("<<ComboboxSelected>>", self._on_custom_seg_change)
        row += 1

        ttk.Label(frame, text="Decision Algorithm").grid(row=row, column=0, sticky="w", padx=10, pady=4)
        self.custom_dec_combo = ttk.Combobox(
            frame, textvariable=self.custom_dec_var,
            values=[DECISION_LABELS.get(k, k) for k in DECISION_OPTIONS],
            state="readonly", width=30
        )
        self.custom_dec_combo.grid(row=row, column=1, sticky="w", padx=10, pady=4)
        self.custom_dec_combo.set(DECISION_LABELS.get(self.custom_dec_var.get(), self.custom_dec_var.get()))
        row += 1

        ttk.Label(frame, text="SSIM Preview Algorithm").grid(row=row, column=0, sticky="w", padx=10, pady=4)
        self.custom_ssim_combo = ttk.Combobox(
            frame, textvariable=self.custom_ssim_var,
            values=[SSIM_LABELS.get(k, k) for k in SSIM_OPTIONS],
            state="readonly", width=30
        )
        self.custom_ssim_combo.grid(row=row, column=1, sticky="w", padx=10, pady=4)
        self.custom_ssim_combo.set(SSIM_LABELS.get(self.custom_ssim_var.get(), self.custom_ssim_var.get()))
        row += 1

        # ── Compatibility warning ──
        self.compat_label = ttk.Label(frame, text="", foreground="#ff3333", font=("Inter", 9))
        self.compat_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=5)
        row += 1

        # ── Active config display ──
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        ttk.Label(frame, text="Active Configuration", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=5
        )
        row += 1

        self.active_info_label = ttk.Label(frame, text="", font=("Arial", 9))
        self.active_info_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=5)
        row += 1

        frame.columnconfigure(1, weight=1)

        # Apply button (disabled by default — enabled when settings change)
        self._apply_algo_btn = ttk.Button(
            frame, text="Apply Algorithm Configuration",
            command=self._save_algorithm_preset, state="disabled"
        )
        self._apply_algo_btn.grid(row=row, column=0, columnspan=2, sticky="e", padx=10, pady=10)

        # Initialize display
        self._update_active_info()
        self._update_compatibility_warning()


    def _detect_current_preset(self) -> str:
        """Detect which preset (if any) matches current config."""
        seg = self.detection_cfg.get("segmentation_algorithm", "yolov11n")
        dec = self.decision_cfg.get("decision_algorithm", "mlp")
        ssim_algo = self.compression_cfg.get("ssim_algorithm", "ssim")

        for preset_key, preset in PRESETS.items():
            if (seg == preset["segmentation_algorithm"] and
                dec == preset["decision_algorithm"] and
                ssim_algo == preset["ssim_algorithm"]):
                return preset_key

        return "custom"

    def _on_preset_change(self) -> None:
        self._sync_preset_to_ui()

    def _on_custom_seg_change(self, event=None) -> None:
        """Check QuadTree compatibility when custom segmentation changes."""
        self._update_compatibility_warning()
        self._update_apply_button_state()

    def _on_algo_combo_change(self, event=None) -> None:
        """Called when any algorithm combobox changes — update Apply button state."""
        self._update_compatibility_warning()
        self._update_apply_button_state()

    def _update_apply_button_state(self) -> None:
        """Enable Apply button only if algorithm selection differs from saved config."""
        try:
            seg, dec, ssim_a = self._get_active_algo_keys()
            has_changes = (
                seg != self._initial_seg or
                dec != self._initial_dec or
                ssim_a != self._initial_ssim
            )
            self._apply_algo_btn.config(state="normal" if has_changes else "disabled")
        except AttributeError:
            pass  # Called before widgets are fully initialized

    def _sync_preset_to_ui(self) -> None:
        self._update_active_info()
        self._update_compatibility_warning()

    def _get_active_algo_keys(self):
        """Return the active algorithm keys (internal names)."""
        # Reverse-map display labels to keys
        seg_display = self.custom_seg_combo.get()
        dec_display = self.custom_dec_combo.get()
        ssim_display = self.custom_ssim_combo.get()

        seg_key = next((k for k, v in SEGMENTATION_LABELS.items() if v == seg_display), seg_display)
        dec_key = next((k for k, v in DECISION_LABELS.items() if v == dec_display), dec_display)
        ssim_key = next((k for k, v in SSIM_LABELS.items() if v == ssim_display), ssim_display)

        return seg_key, dec_key, ssim_key

    def _update_active_info(self) -> None:
        seg, dec, ssim_a = self._get_active_algo_keys()
        self.active_info_label.config(
            text=f"Segmentation: {SEGMENTATION_LABELS.get(seg, seg)}  |  "
                 f"Decision: {DECISION_LABELS.get(dec, dec)}  |  "
                 f"SSIM: {SSIM_LABELS.get(ssim_a, ssim_a)}"
        )

    def _update_compatibility_warning(self) -> None:
        seg, _, _ = self._get_active_algo_keys()
        aiw_qs = self.detection_cfg.get("enable_aiw_qs", False)

        if aiw_qs and seg not in QUADTREE_COMPATIBLE:
            self.compat_label.config(
                text=f"⚠  Warning: AIW-QS (QuadTree) is not compatible with '{seg}'. "
                     f"It will be auto-disabled."
            )
        else:
            self.compat_label.config(text="")

    def _save_algorithm_preset(self) -> None:
        seg, dec, ssim_a = self._get_active_algo_keys()

        # Update detection config
        self.detection_cfg["segmentation_algorithm"] = seg
        # Update model path based on algorithm
        model_paths = {"yolov11n": "models/yolov11n-seg.pt", "yolov8n": "models/yolov8n-seg.pt"}
        if seg in model_paths:
            self.detection_cfg["model_path"] = model_paths[seg]

        # Auto-disable QuadTree for incompatible algorithms
        if seg not in QUADTREE_COMPATIBLE and self.detection_cfg.get("enable_aiw_qs", False):
            self.detection_cfg["enable_aiw_qs"] = False

        save_yaml(self.detection_path, self.detection_cfg)

        # Update decision config
        self.decision_cfg["decision_algorithm"] = dec
        save_yaml(self.decision_path, self.decision_cfg)

        # Update compression config
        self.compression_cfg["ssim_algorithm"] = ssim_a
        save_yaml(self.compression_path, self.compression_cfg)

        # Update initial values so Apply button disables again
        self._initial_seg = seg
        self._initial_dec = dec
        self._initial_ssim = ssim_a
        self._update_apply_button_state()

        # Restart backend if running
        if self._is_server_running():
            self._restart_server()
            messagebox.showinfo("Algorithm Config",
                                "Algorithm configuration saved!\nBackend server is restarting...")
        else:
            messagebox.showinfo("Algorithm Config",
                                "Algorithm configuration saved!\nStart the backend server for changes to take effect.")

    # ════════════════════════════════════════════════════════════════
    # Detection Tab
    # ════════════════════════════════════════════════════════════════

    def _build_detection_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Detection")

        cfg = self.detection_cfg
        row = 0

        # Active algorithm display
        seg_algo = cfg.get("segmentation_algorithm", "yolov11n")
        ttk.Label(frame, text=f"Active Algorithm: {SEGMENTATION_LABELS.get(seg_algo, seg_algo)}",
                  font=("Inter", 10, "bold"), foreground="#00ff66").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        # Model path
        ttk.Label(frame, text="Model path", font=("Arial", 10, "bold")).grid(
            row=row, column=0, sticky="w", padx=5, pady=4
        )
        self.det_model_var = tk.StringVar(value=cfg.get("model_path", "models/yolov11n-seg.pt"))
        ttk.Entry(frame, textvariable=self.det_model_var, width=60).grid(
            row=row, column=1, sticky="we", padx=5, pady=4
        )
        row += 1

        # Confidence threshold
        ttk.Label(frame, text="Confidence threshold").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.det_conf_var = tk.DoubleVar(value=float(cfg.get("confidence_threshold", 0.25)))
        ttk.Entry(frame, textvariable=self.det_conf_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        # IoU threshold
        ttk.Label(frame, text="IoU threshold").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.det_iou_var = tk.DoubleVar(value=float(cfg.get("iou_threshold", 0.45)))
        ttk.Entry(frame, textvariable=self.det_iou_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        # AIW-QS Section
        ttk.Label(frame, text="AIW-QS (Adaptive Quadtree Segmentation)", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        # Compatibility note
        self.aiw_compat_label = ttk.Label(frame, text="", foreground="#ffcc00", font=("Inter", 8, "italic"))
        self.aiw_compat_label.grid(row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2)
        if seg_algo not in QUADTREE_COMPATIBLE:
            self.aiw_compat_label.config(text=f"⚠ Not compatible with {seg_algo}")
        row += 1

        self.det_aiw_var = tk.BooleanVar(value=bool(cfg.get("enable_aiw_qs", False)))
        aiw_check = ttk.Checkbutton(
            frame, text="Enable AIW-QS Enhancement",
            variable=self.det_aiw_var, command=self._toggle_aiw_qs_fields
        )
        aiw_check.grid(row=row, column=0, columnspan=2, sticky="w", padx=20, pady=4)
        row += 1

        ttk.Label(frame, text="AIW-QS min size (px)").grid(row=row, column=0, sticky="w", padx=40, pady=4)
        self.det_aiw_min_var = tk.IntVar(value=int(cfg.get("aiw_qs_min_size", 32)))
        self.det_aiw_min_entry = ttk.Entry(frame, textvariable=self.det_aiw_min_var, width=10)
        self.det_aiw_min_entry.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        ttk.Label(frame, text="AIW-QS max depth").grid(row=row, column=0, sticky="w", padx=40, pady=4)
        self.det_aiw_max_var = tk.IntVar(value=int(cfg.get("aiw_qs_max_depth", 6)))
        self.det_aiw_max_entry = ttk.Entry(frame, textvariable=self.det_aiw_max_var, width=10)
        self.det_aiw_max_entry.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        ttk.Label(frame, text="AIW-QS complexity threshold").grid(row=row, column=0, sticky="w", padx=40, pady=4)
        self.det_aiw_thr_var = tk.DoubleVar(value=float(cfg.get("aiw_qs_complexity_threshold", 0.3)))
        self.det_aiw_thr_entry = ttk.Entry(frame, textvariable=self.det_aiw_thr_var, width=10)
        self.det_aiw_thr_entry.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        self._toggle_aiw_qs_fields()

        frame.columnconfigure(1, weight=1)

        ttk.Button(frame, text="Save Detection Config", command=self._save_detection).grid(
            row=row + 1, column=0, columnspan=2, sticky="e", padx=5, pady=10
        )

    def _toggle_aiw_qs_fields(self):
        state = 'normal' if self.det_aiw_var.get() else 'disabled'
        self.det_aiw_min_entry.config(state=state)
        self.det_aiw_max_entry.config(state=state)
        self.det_aiw_thr_entry.config(state=state)

    def _save_detection(self) -> None:
        self.detection_cfg["model_path"] = self.det_model_var.get()
        self.detection_cfg["confidence_threshold"] = float(self.det_conf_var.get())
        self.detection_cfg["iou_threshold"] = float(self.det_iou_var.get())
        self.detection_cfg["enable_aiw_qs"] = bool(self.det_aiw_var.get())
        self.detection_cfg["aiw_qs_min_size"] = int(self.det_aiw_min_var.get())
        self.detection_cfg["aiw_qs_max_depth"] = int(self.det_aiw_max_var.get())
        self.detection_cfg["aiw_qs_complexity_threshold"] = float(self.det_aiw_thr_var.get())

        save_yaml(self.detection_path, self.detection_cfg)
        messagebox.showinfo("Detection Config", "Detection configuration saved successfully!")

    # ════════════════════════════════════════════════════════════════
    # Decision Tab
    # ════════════════════════════════════════════════════════════════

    def _build_decision_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Decision")

        cfg = self.decision_cfg
        row = 0

        # Active algorithm display
        dec_algo = cfg.get("decision_algorithm", "mlp")
        ttk.Label(frame, text=f"Active Algorithm: {DECISION_LABELS.get(dec_algo, dec_algo)}",
                  font=("Inter", 10, "bold"), foreground="#00ff66").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        # Common settings
        ttk.Label(frame, text="Common Settings", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=(10, 4)
        )
        row += 1

        ttk.Label(frame, text="Target file size ratio (0–1)").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.dec_target_ratio_var = tk.DoubleVar(value=float(cfg.get("target_file_size_ratio", 0.5)))
        ttk.Entry(frame, textvariable=self.dec_target_ratio_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Target average SSIM (0–1)").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.dec_target_ssim_var = tk.DoubleVar(value=float(cfg.get("target_average_ssim", 0.85)))
        ttk.Entry(frame, textvariable=self.dec_target_ssim_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Min quality").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.dec_min_q_var = tk.IntVar(value=int(cfg.get("min_quality", 30)))
        ttk.Entry(frame, textvariable=self.dec_min_q_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Max quality").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.dec_max_q_var = tk.IntVar(value=int(cfg.get("max_quality", 95)))
        ttk.Entry(frame, textvariable=self.dec_max_q_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        codec_priority = cfg.get("codec_priority", ["heic", "jpeg", "png"])
        ttk.Label(frame, text="Codec priority (comma-separated)").grid(
            row=row, column=0, sticky="w", padx=5, pady=4
        )
        self.dec_codec_prio_var = tk.StringVar(value=", ".join(codec_priority))
        ttk.Entry(frame, textvariable=self.dec_codec_prio_var, width=40).grid(
            row=row, column=1, sticky="we", padx=5, pady=4
        )
        row += 1

        self.dec_var_q_var = tk.BooleanVar(value=bool(cfg.get("enable_variable_quality", True)))
        ttk.Checkbutton(frame, text="Enable variable per-region quality", variable=self.dec_var_q_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        # ── Algorithm-specific settings ──
        # MLP settings
        self.mlp_frame = ttk.LabelFrame(frame, text="MLP Settings", padding=5)
        self.mlp_frame.grid(row=row, column=0, columnspan=2, sticky="ew", padx=5, pady=5)

        ttk.Label(self.mlp_frame, text="MLP model path").grid(row=0, column=0, sticky="w", padx=5, pady=4)
        self.dec_mlp_path_var = tk.StringVar(value=cfg.get("mlp_model_path", "models/decision_mlp.pth"))
        ttk.Entry(self.mlp_frame, textvariable=self.dec_mlp_path_var, width=40).grid(
            row=0, column=1, sticky="we", padx=5, pady=4
        )
        self.mlp_frame.columnconfigure(1, weight=1)
        row += 1

        # RF settings
        self.rf_frame = ttk.LabelFrame(frame, text="Random Forest Settings", padding=5)
        self.rf_frame.grid(row=row, column=0, columnspan=2, sticky="ew", padx=5, pady=5)

        ttk.Label(self.rf_frame, text="RF model path").grid(row=0, column=0, sticky="w", padx=5, pady=4)
        self.dec_rf_path_var = tk.StringVar(value=cfg.get("rf_model_path", "models/decision_rf.joblib"))
        ttk.Entry(self.rf_frame, textvariable=self.dec_rf_path_var, width=40).grid(
            row=0, column=1, sticky="we", padx=5, pady=4
        )

        ttk.Label(self.rf_frame, text="Number of trees").grid(row=1, column=0, sticky="w", padx=5, pady=4)
        self.dec_rf_nestim_var = tk.IntVar(value=int(cfg.get("rf_n_estimators", 100)))
        ttk.Entry(self.rf_frame, textvariable=self.dec_rf_nestim_var, width=10).grid(
            row=1, column=1, sticky="w", padx=5, pady=4
        )

        ttk.Label(self.rf_frame, text="Max tree depth").grid(row=2, column=0, sticky="w", padx=5, pady=4)
        self.dec_rf_depth_var = tk.IntVar(value=int(cfg.get("rf_max_depth", 10)))
        ttk.Entry(self.rf_frame, textvariable=self.dec_rf_depth_var, width=10).grid(
            row=2, column=1, sticky="w", padx=5, pady=4
        )

        ttk.Label(self.rf_frame, text="Min samples split").grid(row=3, column=0, sticky="w", padx=5, pady=4)
        self.dec_rf_split_var = tk.IntVar(value=int(cfg.get("rf_min_samples_split", 5)))
        ttk.Entry(self.rf_frame, textvariable=self.dec_rf_split_var, width=10).grid(
            row=3, column=1, sticky="w", padx=5, pady=4
        )
        self.rf_frame.columnconfigure(1, weight=1)
        row += 1

        # Show/hide based on active algorithm
        self._toggle_decision_algo_panels()

        frame.columnconfigure(1, weight=1)

        ttk.Button(frame, text="Save Decision Config", command=self._save_decision).grid(
            row=row + 1, column=0, columnspan=2, sticky="e", padx=5, pady=10
        )

    def _toggle_decision_algo_panels(self):
        """Show only the panel for the active decision algorithm."""
        algo = self.decision_cfg.get("decision_algorithm", "mlp")
        if algo == "mlp":
            self.mlp_frame.grid()
            self.rf_frame.grid_remove()
        elif algo == "random_forest":
            self.mlp_frame.grid_remove()
            self.rf_frame.grid()
        else:
            self.mlp_frame.grid()
            self.rf_frame.grid()

    def _save_decision(self) -> None:
        self.decision_cfg["target_file_size_ratio"] = float(self.dec_target_ratio_var.get())
        self.decision_cfg["target_average_ssim"] = float(self.dec_target_ssim_var.get())
        self.decision_cfg["min_quality"] = int(self.dec_min_q_var.get())
        self.decision_cfg["max_quality"] = int(self.dec_max_q_var.get())

        codecs_raw = self.dec_codec_prio_var.get()
        codecs_clean = [c.strip() for c in codecs_raw.split(",") if c.strip()]
        if codecs_clean:
            self.decision_cfg["codec_priority"] = codecs_clean

        self.decision_cfg["enable_variable_quality"] = bool(self.dec_var_q_var.get())
        self.decision_cfg["mlp_model_path"] = self.dec_mlp_path_var.get()
        self.decision_cfg["rf_model_path"] = self.dec_rf_path_var.get()
        self.decision_cfg["rf_n_estimators"] = int(self.dec_rf_nestim_var.get())
        self.decision_cfg["rf_max_depth"] = int(self.dec_rf_depth_var.get())
        self.decision_cfg["rf_min_samples_split"] = int(self.dec_rf_split_var.get())

        save_yaml(self.decision_path, self.decision_cfg)
        messagebox.showinfo("Decision Config", "Decision configuration saved successfully!")

    # ════════════════════════════════════════════════════════════════
    # Compression Tab
    # ════════════════════════════════════════════════════════════════

    def _build_compression_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Compression")

        cfg = self.compression_cfg
        row = 0

        # Preview settings
        ttk.Label(frame, text="Preview Settings", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        self.comp_preview_var = tk.BooleanVar(value=bool(cfg.get("enable_preview", True)))
        ttk.Checkbutton(frame, text="Enable preview generation", variable=self.comp_preview_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=4
        )
        row += 1

        ttk.Label(frame, text="Preview max dimension (px)").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.comp_prev_dim_var = tk.IntVar(value=int(cfg.get("preview_max_dimension", 1920)))
        ttk.Entry(frame, textvariable=self.comp_prev_dim_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        # FAT-TBP Section
        ttk.Label(frame, text="FAT-TBP (Two-Tier Bitstream Prioritization)", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        self.comp_fattbp_var = tk.BooleanVar(value=bool(cfg.get("enable_fat_tbp", False)))
        fattbp_check = ttk.Checkbutton(
            frame, text="Enable FAT-TBP (Progressive Loading)",
            variable=self.comp_fattbp_var, command=self._toggle_fattbp_fields
        )
        fattbp_check.grid(row=row, column=0, columnspan=2, sticky="w", padx=20, pady=4)
        row += 1

        fat_tbp_settings = cfg.get('fat_tbp_settings', {})

        ttk.Label(frame, text="Tier 1 Quality (low)").grid(row=row, column=0, sticky="w", padx=40, pady=4)
        self.comp_tier1_var = tk.IntVar(value=int(fat_tbp_settings.get("tier1_quality", 20)))
        self.comp_tier1_entry = ttk.Entry(frame, textvariable=self.comp_tier1_var, width=10)
        self.comp_tier1_entry.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        ttk.Label(frame, text="Tier 2 Quality (high)").grid(row=row, column=0, sticky="w", padx=40, pady=4)
        self.comp_tier2_var = tk.IntVar(value=int(fat_tbp_settings.get("tier2_quality", 80)))
        self.comp_tier2_entry = ttk.Entry(frame, textvariable=self.comp_tier2_var, width=10)
        self.comp_tier2_entry.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        self.comp_progressive_var = tk.BooleanVar(value=bool(fat_tbp_settings.get("progressive_enable", True)))
        self.comp_progressive_check = ttk.Checkbutton(
            frame, text="Enable progressive mode", variable=self.comp_progressive_var
        )
        self.comp_progressive_check.grid(row=row, column=0, columnspan=2, sticky="w", padx=40, pady=4)
        row += 1

        self._toggle_fattbp_fields()

        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        # SSIM Computation Section
        ttk.Label(frame, text="Quality Metric Computation", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=4
        )
        row += 1

        # Active SSIM algorithm display
        ssim_algo = cfg.get("ssim_algorithm", "ssim")
        ttk.Label(frame, text=f"Active: {SSIM_LABELS.get(ssim_algo, ssim_algo)}",
                  foreground="#00ff66", font=("Inter", 9, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        ttk.Label(frame, text="SSIM Device").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.comp_ssim_device_var = tk.StringVar(value=cfg.get("ssim_device", "cpu"))
        ssim_combo = ttk.Combobox(
            frame, textvariable=self.comp_ssim_device_var,
            values=["cpu", "gpu"], state='readonly', width=10
        )
        ssim_combo.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        ttk.Label(frame, text="Note: GPU requires PyTorch with CUDA", font=("Arial", 8, "italic")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        # Separator
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        # Other settings
        ttk.Label(frame, text="Temp directory").grid(row=row, column=0, sticky="w", padx=5, pady=4)
        self.comp_temp_dir_var = tk.StringVar(value=cfg.get("temp_dir", "temp/compressed"))
        ttk.Entry(frame, textvariable=self.comp_temp_dir_var, width=40).grid(
            row=row, column=1, sticky="we", padx=5, pady=4
        )

        frame.columnconfigure(1, weight=1)

        ttk.Button(frame, text="Save Compression Config", command=self._save_compression).grid(
            row=row + 1, column=0, columnspan=2, sticky="e", padx=5, pady=10
        )

    def _toggle_fattbp_fields(self):
        state = 'normal' if self.comp_fattbp_var.get() else 'disabled'
        self.comp_tier1_entry.config(state=state)
        self.comp_tier2_entry.config(state=state)
        self.comp_progressive_check.config(state=state)

    def _save_compression(self) -> None:
        self.compression_cfg["enable_preview"] = bool(self.comp_preview_var.get())
        self.compression_cfg["enable_fat_tbp"] = bool(self.comp_fattbp_var.get())
        self.compression_cfg["preview_max_dimension"] = int(self.comp_prev_dim_var.get())
        self.compression_cfg["temp_dir"] = self.comp_temp_dir_var.get()
        self.compression_cfg["ssim_device"] = self.comp_ssim_device_var.get()

        if 'fat_tbp_settings' not in self.compression_cfg:
            self.compression_cfg['fat_tbp_settings'] = {}

        self.compression_cfg['fat_tbp_settings']['tier1_quality'] = int(self.comp_tier1_var.get())
        self.compression_cfg['fat_tbp_settings']['tier2_quality'] = int(self.comp_tier2_var.get())
        self.compression_cfg['fat_tbp_settings']['progressive_enable'] = bool(self.comp_progressive_var.get())

        save_yaml(self.compression_path, self.compression_cfg)
        messagebox.showinfo("Compression Config", "Compression configuration saved successfully!")

    # ════════════════════════════════════════════════════════════════
    # System Tab (Worker Threads)
    # ════════════════════════════════════════════════════════════════

    def _build_system_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="System")

        cfg = self.system_cfg
        row = 0

        ttk.Label(frame, text="System / Performance Settings", font=("Arial", 12, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 5)
        )
        row += 1

        ttk.Label(frame, text="Configure concurrency and resource limits for the backend server.",
                  font=("Arial", 9)).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 10)
        )
        row += 1

        # Worker threads
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=5)
        row += 1

        ttk.Label(frame, text="Concurrent Worker Threads", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=4
        )
        row += 1

        ttk.Label(frame, text="Number of concurrent heavy jobs (Detection + Compression).\n"
                              "Higher values use more CPU/GPU memory but process more images simultaneously.",
                  font=("Arial", 8, "italic"), foreground="gray").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        ttk.Label(frame, text="Max worker threads").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.sys_workers_var = tk.IntVar(value=int(cfg.get("max_concurrent_workers", 2)))
        worker_frame = ttk.Frame(frame)
        worker_frame.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        self.sys_workers_scale = ttk.Scale(
            worker_frame, from_=1, to=8, variable=self.sys_workers_var,
            orient=tk.HORIZONTAL, length=200, command=lambda v: self.sys_workers_var.set(int(float(v)))
        )
        self.sys_workers_scale.pack(side=tk.LEFT)
        self.sys_workers_label = ttk.Label(worker_frame, text=str(self.sys_workers_var.get()),
                                           font=("Arial", 10, "bold"), width=3)
        self.sys_workers_label.pack(side=tk.LEFT, padx=(10, 0))
        self.sys_workers_scale.configure(
            command=lambda v: (self.sys_workers_var.set(int(float(v))),
                               self.sys_workers_label.config(text=str(int(float(v)))))
        )
        row += 1

        ttk.Label(frame, text="Recommendation: 1-2 for laptops, 2-4 for desktops, 4-8 for servers",
                  font=("Arial", 8, "italic"), foreground="gray").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        # Thread pool extra threads
        ttk.Label(frame, text="Extra thread pool threads").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.sys_extra_threads_var = tk.IntVar(value=int(cfg.get("extra_thread_pool", 2)))
        ttk.Entry(frame, textvariable=self.sys_extra_threads_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Additional threads for lightweight tasks (encoding, I/O). Default: 2",
                  font=("Arial", 8, "italic"), foreground="gray").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        # Rate limiting
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        ttk.Label(frame, text="Rate Limiting", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=4
        )
        row += 1

        ttk.Label(frame, text="Max requests per minute (per client)").grid(
            row=row, column=0, sticky="w", padx=20, pady=4
        )
        self.sys_rate_limit_var = tk.IntVar(value=int(cfg.get("rate_limit_max_requests", 30)))
        ttk.Entry(frame, textvariable=self.sys_rate_limit_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        frame.columnconfigure(1, weight=1)

        ttk.Button(frame, text="Save System Config", command=self._save_system).grid(
            row=row + 1, column=0, columnspan=2, sticky="e", padx=10, pady=10
        )

    def _save_system(self) -> None:
        self.system_cfg["max_concurrent_workers"] = int(self.sys_workers_var.get())
        self.system_cfg["extra_thread_pool"] = int(self.sys_extra_threads_var.get())
        self.system_cfg["rate_limit_max_requests"] = int(self.sys_rate_limit_var.get())
        save_yaml(self.system_path, self.system_cfg)
        messagebox.showinfo(
            "System Config",
            f"System configuration saved!\n\n"
            f"Workers: {self.system_cfg['max_concurrent_workers']}\n"
            f"Extra threads: {self.system_cfg['extra_thread_pool']}\n"
            f"Rate limit: {self.system_cfg['rate_limit_max_requests']}/min\n\n"
            f"Restart the backend server for changes to take effect."
        )

    # ════════════════════════════════════════════════════════════════
    # Frontend Tab (with Resolution Settings)
    # ════════════════════════════════════════════════════════════════

    def _build_frontend_tab(self) -> None:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Frontend")

        row = 0

        ttk.Label(frame, text="Frontend Settings", font=("Arial", 12, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 5)
        )
        row += 1

        self.fe_live_analytics_var = tk.BooleanVar(
            value=bool(self.frontend_cfg.get("live_analytics_enabled", True))
        )
        ttk.Checkbutton(
            frame, text="Enable Live Analytics (Connected indicator on Processing Page)",
            variable=self.fe_live_analytics_var
        ).grid(row=row, column=0, columnspan=2, sticky="w", padx=20, pady=4)
        row += 1

        # ── Resolution Settings ──
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        ttk.Label(frame, text="Accepted Image Resolution Limits", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=4
        )
        row += 1

        ttk.Label(frame, text="Set the minimum and maximum image dimensions the system will accept.\n"
                              "Images outside these bounds will be rejected by the Input Module.",
                  font=("Arial", 8, "italic"), foreground="gray").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        ttk.Label(frame, text="Minimum dimension (px)").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.fe_min_dim_var = tk.IntVar(
            value=int(self.frontend_cfg.get("min_image_dimension", 32))
        )
        ttk.Entry(frame, textvariable=self.fe_min_dim_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Maximum dimension (px)").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.fe_max_dim_var = tk.IntVar(
            value=int(self.frontend_cfg.get("max_image_dimension", 8192))
        )
        ttk.Entry(frame, textvariable=self.fe_max_dim_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Maximum file size (MB)").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.fe_max_filesize_var = tk.IntVar(
            value=int(self.frontend_cfg.get("max_file_size_mb", 50))
        )
        ttk.Entry(frame, textvariable=self.fe_max_filesize_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        # ── Preview / Compression Display Settings ──
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        ttk.Label(frame, text="Preview Resolution", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=4
        )
        row += 1

        ttk.Label(frame, text="Max preview dimension (px)").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        self.fe_preview_dim_var = tk.IntVar(
            value=int(self.frontend_cfg.get("preview_max_dimension", 1920))
        )
        ttk.Entry(frame, textvariable=self.fe_preview_dim_var, width=10).grid(
            row=row, column=1, sticky="w", padx=5, pady=4
        )
        row += 1

        ttk.Label(frame, text="Controls the max size of preview images sent to the browser.\n"
                              "Lower values reduce bandwidth; higher values preserve detail.",
                  font=("Arial", 8, "italic"), foreground="gray").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2
        )
        row += 1

        # ── Mask Canvas Downscale Factor ──
        ttk.Separator(frame, orient='horizontal').grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1

        ttk.Label(frame, text="Edit-Mask Canvas Performance", font=("Arial", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=10, pady=4
        )
        row += 1

        ttk.Label(frame, text="Mask Canvas Downscale Factor").grid(row=row, column=0, sticky="w", padx=20, pady=4)
        _factor_raw = self.frontend_cfg.get("mask_downscale_factor", 1.0)
        self.fe_mask_scale_var = tk.StringVar(value=str(float(_factor_raw)))
        _scale_options = ["1.0", "0.75", "0.5", "0.25"]
        self.fe_mask_scale_combo = ttk.Combobox(
            frame, textvariable=self.fe_mask_scale_var,
            values=_scale_options, state="readonly", width=8
        )
        # Snap to nearest valid option on load
        _closest = min(_scale_options, key=lambda v: abs(float(v) - float(_factor_raw)))
        self.fe_mask_scale_combo.set(_closest)
        self.fe_mask_scale_combo.grid(row=row, column=1, sticky="w", padx=5, pady=4)
        row += 1

        ttk.Label(
            frame,
            text="Downscales the mask painting canvas (NOT the displayed image) in the\n"
                 "Edit-Mask page. Fixes lag when working with high-resolution images.\n"
                 "0.5 = half resolution (4× faster). Backend upscales the mask automatically.\n"
                 "1.0 = full resolution (default, no change).",
            font=("Arial", 8, "italic"), foreground="gray"
        ).grid(row=row, column=0, columnspan=2, sticky="w", padx=20, pady=2)
        row += 1

        frame.columnconfigure(1, weight=1)

        ttk.Button(frame, text="Save Frontend Config", command=self._save_frontend).grid(
            row=row + 1, column=0, columnspan=2, sticky="e", padx=10, pady=10
        )

    def _save_frontend(self) -> None:
        self.frontend_cfg["live_analytics_enabled"] = bool(self.fe_live_analytics_var.get())
        self.frontend_cfg["min_image_dimension"] = int(self.fe_min_dim_var.get())
        self.frontend_cfg["max_image_dimension"] = int(self.fe_max_dim_var.get())
        self.frontend_cfg["max_file_size_mb"] = int(self.fe_max_filesize_var.get())
        self.frontend_cfg["preview_max_dimension"] = int(self.fe_preview_dim_var.get())
        self.frontend_cfg["mask_downscale_factor"] = float(self.fe_mask_scale_var.get())
        save_yaml(self.frontend_path, self.frontend_cfg)

        # Also sync preview_max_dimension to compression config (where CompressionModule reads it)
        self.compression_cfg["preview_max_dimension"] = int(self.fe_preview_dim_var.get())
        save_yaml(self.compression_path, self.compression_cfg)

        messagebox.showinfo("Frontend Config", "Frontend configuration saved successfully!")

    # ════════════════════════════════════════════════════════════════
    # Bottom Bar — with Run / Stop Server button
    # ════════════════════════════════════════════════════════════════

    def _build_bottom_bar(self) -> None:
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, padx=10, pady=(0, 10))

        # Run / Stop server button
        self._run_btn = ttk.Button(bar, text="Run Server", command=self._toggle_server)
        self._run_btn.pack(side=tk.LEFT, padx=(0, 5))

        # Server status indicator
        self._status_label = ttk.Label(bar, text="  Stopped", foreground="#8aa39b",
                                       font=("Inter", 9, "bold"))
        self._status_label.pack(side=tk.LEFT, padx=(0, 15))

        ttk.Button(bar, text="Reload from Disk", command=self._reload_all).pack(side=tk.LEFT, padx=5)

        ttk.Button(bar, text="Quit", command=self._on_close).pack(side=tk.RIGHT)

        # Periodically refresh server status indicator
        self._refresh_server_status()

        # ── Auto-start server if --run flag is passed ──
        if "--run" in sys.argv:
            self.after(1000, self._start_server)

    # ════════════════════════════════════════════════════════════════
    # Server Process Management
    # ════════════════════════════════════════════════════════════════

    def _is_port_in_use(self, port: int = 8000) -> bool:
        """Check if the backend port is already bound (server running)."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex(("127.0.0.1", port)) == 0

    def _is_server_running(self) -> bool:
        """Check if we have a live server process OR the port is already in use."""
        if self._server_process is not None:
            if self._server_process.poll() is None:
                return True
            # Process exited — clean up reference
            self._server_process = None
        return self._is_port_in_use(self._server_port)

    def _toggle_server(self) -> None:
        """Run or stop the backend server."""
        if self._is_server_running():
            self._stop_server()
        else:
            self._start_server()

    def _start_server(self) -> None:
        """Launch the backend server in a new terminal window."""
        main_py = PROJECT_ROOT / "main.py"
        if not main_py.exists():
            messagebox.showerror("Error", f"main.py not found at:\n{main_py}")
            return

        try:
            # Launch uvicorn in a new console window
            cmd = [
                sys.executable, "-m", "uvicorn",
                "main:app",
                "--host", "0.0.0.0",
                "--port", str(self._server_port),
                "--reload"
            ]
            self._server_process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
            self._run_btn.config(text="Stop Server")
            self._status_label.config(text="  Starting...", foreground="#ffcc00")
        except Exception as e:
            messagebox.showerror("Server Error", f"Failed to start server:\n{e}")

    def _stop_server(self) -> None:
        """Terminate the server process tree we started."""
        if self._server_process is not None:
            pid = self._server_process.pid
            try:
                # Kill entire process tree on Windows (uvicorn spawns children)
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True, timeout=8
                )
            except Exception:
                try:
                    self._server_process.kill()
                except OSError:
                    pass
            self._server_process = None

        # Fallback: if port is still occupied, kill whatever holds it
        if self._is_port_in_use(self._server_port):
            self._kill_process_on_port(self._server_port)

        self._run_btn.config(text="Run Server")
        self._status_label.config(text="  Stopped", foreground="#8aa39b")

    def _kill_process_on_port(self, port: int) -> None:
        """Find and kill any process occupying the given port (Windows)."""
        try:
            result = subprocess.run(
                ["netstat", "-ano"],
                capture_output=True, text=True, timeout=5
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and "LISTENING" in line:
                    parts = line.split()
                    pid_str = parts[-1]
                    if pid_str.isdigit():
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", pid_str],
                            capture_output=True, timeout=5
                        )
        except Exception:
            pass

    def _restart_server(self) -> None:
        """Stop and re-start the backend server."""
        self._stop_server()
        self.after(500, self._start_server)

    def _refresh_server_status(self) -> None:
        """Periodically update the status indicator and button text."""
        running = self._is_server_running()
        if running:
            self._run_btn.config(text="Stop Server")
            self._status_label.config(text="  Running", foreground="#00ff66")
        else:
            self._run_btn.config(text="Run Server")
            self._status_label.config(text="  Stopped", foreground="#8aa39b")
        # Re-check every 3 seconds
        self.after(3000, self._refresh_server_status)

    def _on_close(self) -> None:
        """Handle window close — stop server if we spawned it."""
        if self._server_process is not None and self._server_process.poll() is None:
            if messagebox.askyesno("Quit",
                                    "The backend server is still running.\n"
                                    "Stop it before closing?"):
                self._stop_server()
        self.destroy()

    # ════════════════════════════════════════════════════════════════
    # Reload
    # ════════════════════════════════════════════════════════════════

    def _reload_all(self) -> None:
        self.detection_cfg = load_yaml(self.detection_path)
        self.decision_cfg = load_yaml(self.decision_path)
        self.compression_cfg = load_yaml(self.compression_path)
        self.frontend_cfg = load_yaml(self.frontend_path)
        self.system_cfg = load_yaml(self.system_path)
        messagebox.showinfo("Reload", "Configurations reloaded. Please restart the GUI to see changes in the interface.")


if __name__ == "__main__":
    app = DevConfigGUI()
    app.mainloop()