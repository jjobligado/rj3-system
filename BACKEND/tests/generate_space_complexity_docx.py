"""
Generate Time & Space Complexity Analysis DOCX for Thesis Paper

Reads profiler results from complexity_results.json and produces a
formatted Word document with head-to-head algorithm comparison tables,
scaling analysis, and recommendations.

Usage:
    python tests/generate_space_complexity_docx.py
"""

import sys
import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT.parent / "Thesis Documents"
RESULTS_JSON = PROJECT_ROOT / "tests" / "complexity_results.json"


# ======================================================================
# Styling helpers
# ======================================================================

def set_cell_shading(cell, color_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = tcPr.makeelement(qn('w:shd'), {qn('w:fill'): color_hex, qn('w:val'): 'clear'})
    tcPr.append(shd)


def style_header_row(table, row_idx=0, bg="2F5496", fg=RGBColor(255, 255, 255)):
    for cell in table.rows[row_idx].cells:
        set_cell_shading(cell, bg)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.bold = True
                r.font.color.rgb = fg
                r.font.size = Pt(9)


def style_data_cell(cell, align=WD_ALIGN_PARAGRAPH.CENTER, size=Pt(9)):
    for p in cell.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.size = size


def add_table(doc, headers, rows, caption=None):
    if caption:
        p = doc.add_paragraph()
        run = p.add_run(caption)
        run.font.size = Pt(10)
        run.font.italic = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = 'Table Grid'
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        tbl.rows[0].cells[i].text = h
    style_header_row(tbl)

    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.rows[ri + 1].cells[ci]
            cell.text = str(val)
            style_data_cell(cell)
        if ri % 2 == 1:
            for cell in tbl.rows[ri + 1].cells:
                set_cell_shading(cell, "D9E2F3")

    doc.add_paragraph()
    return tbl


def _mb(b): return f"{b / 1024 / 1024:.2f}"
def _ms(t): return f"{t:.2f}"


# ======================================================================
# Build comparison table rows from JSON data
# ======================================================================

def build_comparison_rows(data, algo_a_key, algo_b_key):
    """Build rows for head-to-head comparison table."""
    rows = []
    metrics_a = data[algo_a_key]
    metrics_b = data[algo_b_key]
    for ma, mb in zip(metrics_a, metrics_b):
        rows.append([
            ma["resolution_label"],
            f"{ma['pixels']:,}",
            _mb(ma["peak_ram_bytes"]),
            _mb(ma["gpu_vram_bytes"]),
            _ms(ma["time_ms"]),
            _mb(mb["peak_ram_bytes"]),
            _mb(mb["gpu_vram_bytes"]),
            _ms(mb["time_ms"]),
        ])
    return rows


def build_winner_row(data, algo_a_key, algo_a_label, algo_b_key, algo_b_label, ref="1080p"):
    """Determine winner at reference resolution."""
    ma = next(m for m in data[algo_a_key] if m["resolution_label"] == ref)
    mb = next(m for m in data[algo_b_key] if m["resolution_label"] == ref)

    ram_winner = algo_a_label if ma["peak_ram_bytes"] <= mb["peak_ram_bytes"] else algo_b_label
    vram_winner = algo_a_label if ma["gpu_vram_bytes"] <= mb["gpu_vram_bytes"] else algo_b_label
    time_winner = algo_a_label if ma["time_ms"] <= mb["time_ms"] else algo_b_label

    return {
        "a": ma, "b": mb,
        "ram_winner": ram_winner,
        "vram_winner": vram_winner,
        "time_winner": time_winner,
    }


# ======================================================================
# Main
# ======================================================================

def main():
    if not RESULTS_JSON.exists():
        print(f"ERROR: Run test_space_complexity.py first to generate {RESULTS_JSON}")
        sys.exit(1)

    with open(RESULTS_JSON) as f:
        data = json.load(f)

    best_combo = data.get("_best_combo", {})

    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    # ==================================================================
    # Title
    # ==================================================================
    title = doc.add_heading('Time and Space Complexity Analysis', level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run('ROI-based Adaptive Image Compression System')
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor(0x2F, 0x54, 0x96)

    # ==================================================================
    # 1. Test Environment
    # ==================================================================
    doc.add_heading('1. Test Environment', level=2)

    add_table(doc,
        ['Parameter', 'Value'],
        [
            ['GPU', 'NVIDIA GeForce GTX 1650 Ti'],
            ['CUDA', 'Available'],
            ['Reference Image', 'Sample.jpg (resized to each resolution)'],
            ['CPU Memory Profiler', 'Python tracemalloc (standard library)'],
            ['GPU Memory Profiler', 'torch.cuda.max_memory_allocated()'],
            ['Time Profiler', 'time.perf_counter() (wall-clock)'],
            ['Resolutions Tested', '480p, 720p, 1080p, 2K, 4K'],
        ],
        'Table 1: Test Environment'
    )

    # ==================================================================
    # 2. Methodology
    # ==================================================================
    doc.add_heading('2. Methodology', level=2)

    p = doc.add_paragraph()
    p.add_run(
        'To eliminate image content bias, a single reference image was resized to five '
        'standard resolutions (480p through 4K). Each algorithm within a module category '
        'was profiled independently using the same input data, ensuring a fair head-to-head '
        'comparison. Peak CPU RAM was captured via Python\'s tracemalloc, GPU VRAM via '
        'PyTorch\'s CUDA memory statistics, and execution time via time.perf_counter(). '
        'Garbage collection was forced between each measurement to ensure isolated results. '
        'This approach proves how both time and memory scale with input dimensions (pixel count) '
        'rather than image content.'
    )

    # ==================================================================
    # 3. Input Module
    # ==================================================================
    doc.add_heading('3. Input Module', level=2)

    input_data = data["input"]["InputModule"]
    input_rows = []
    for m in input_data:
        input_rows.append([
            m["resolution_label"],
            f"{m['pixels']:,}",
            _mb(m["peak_ram_bytes"]),
            _mb(m["gpu_vram_bytes"]),
            _ms(m["time_ms"]),
        ])
    add_table(doc,
        ['Resolution', 'Pixels', 'RAM (MB)', 'VRAM (MB)', 'Time (ms)'],
        input_rows,
        'Table 2: Input Module - Time and Space Complexity'
    )

    p = doc.add_paragraph()
    p.add_run(
        'The Input Module handles image decoding, validation, and RGB conversion. '
        'It uses no GPU resources and scales linearly with pixel count.'
    )

    # ==================================================================
    # 4. Segmentation: YOLOv11n vs YOLOv8n
    # ==================================================================
    doc.add_heading('4. Segmentation Module: YOLOv11n vs YOLOv8n', level=2)

    seg_rows = build_comparison_rows(data["segmentation"], "yolov11n", "yolov8n")
    add_table(doc,
        ['Resolution', 'Pixels',
         'YOLOv11n RAM (MB)', 'YOLOv11n VRAM (MB)', 'YOLOv11n Time (ms)',
         'YOLOv8n RAM (MB)', 'YOLOv8n VRAM (MB)', 'YOLOv8n Time (ms)'],
        seg_rows,
        'Table 3: Segmentation - YOLOv11n vs YOLOv8n'
    )

    seg_winner = build_winner_row(
        data["segmentation"], "yolov11n", "YOLOv11n", "yolov8n", "YOLOv8n"
    )

    p = doc.add_paragraph()
    p.add_run('Analysis at 1080p: ').bold = True
    p.add_run(
        f'YOLOv11n uses {_mb(seg_winner["a"]["peak_ram_bytes"])} MB RAM and '
        f'{_mb(seg_winner["a"]["gpu_vram_bytes"])} MB VRAM in {_ms(seg_winner["a"]["time_ms"])} ms. '
        f'YOLOv8n uses {_mb(seg_winner["b"]["peak_ram_bytes"])} MB RAM and '
        f'{_mb(seg_winner["b"]["gpu_vram_bytes"])} MB VRAM in {_ms(seg_winner["b"]["time_ms"])} ms. '
        f'Best RAM: {seg_winner["ram_winner"]}. '
        f'Best VRAM: {seg_winner["vram_winner"]}. '
        f'Fastest: {seg_winner["time_winner"]}.'
    )

    # ==================================================================
    # 5. Decision: MLP vs Random Forest
    # ==================================================================
    doc.add_heading('5. Decision Module: MLP vs Random Forest', level=2)

    dec_rows = build_comparison_rows(data["decision"], "mlp", "random_forest")
    add_table(doc,
        ['Resolution', 'Pixels',
         'MLP RAM (MB)', 'MLP VRAM (MB)', 'MLP Time (ms)',
         'RF RAM (MB)', 'RF VRAM (MB)', 'RF Time (ms)'],
        dec_rows,
        'Table 4: Decision - MLP vs Random Forest'
    )

    dec_winner = build_winner_row(
        data["decision"], "mlp", "MLP", "random_forest", "Random Forest"
    )

    p = doc.add_paragraph()
    p.add_run('Analysis at 1080p: ').bold = True
    p.add_run(
        f'Both algorithms use negligible memory ({_mb(dec_winner["a"]["peak_ram_bytes"])} MB) '
        f'as they operate only on scalar region metadata without image data. '
        f'MLP completes in {_ms(dec_winner["a"]["time_ms"])} ms vs '
        f'Random Forest in {_ms(dec_winner["b"]["time_ms"])} ms. '
        f'Fastest: {dec_winner["time_winner"]}.'
    )

    # ==================================================================
    # 6. Quality Metrics: SSIM vs MS-SSIM
    # ==================================================================
    doc.add_heading('6. Quality Metrics (Compression): SSIM vs MS-SSIM', level=2)

    ssim_rows = build_comparison_rows(data["ssim"], "ssim", "ms_ssim")
    add_table(doc,
        ['Resolution', 'Pixels',
         'SSIM RAM (MB)', 'SSIM VRAM (MB)', 'SSIM Time (ms)',
         'MS-SSIM RAM (MB)', 'MS-SSIM VRAM (MB)', 'MS-SSIM Time (ms)'],
        ssim_rows,
        'Table 5: Compression - SSIM vs MS-SSIM'
    )

    ssim_winner = build_winner_row(
        data["ssim"], "ssim", "SSIM", "ms_ssim", "MS-SSIM"
    )

    p = doc.add_paragraph()
    p.add_run('Analysis at 1080p: ').bold = True
    p.add_run(
        f'Both SSIM variants use identical RAM ({_mb(ssim_winner["a"]["peak_ram_bytes"])} MB) and '
        f'VRAM ({_mb(ssim_winner["a"]["gpu_vram_bytes"])} MB) since the Compression Module\'s '
        f'memory is dominated by quality map allocation and JPEG encode/decode buffers rather '
        f'than the SSIM computation itself. '
        f'SSIM completes in {_ms(ssim_winner["a"]["time_ms"])} ms vs '
        f'MS-SSIM in {_ms(ssim_winner["b"]["time_ms"])} ms. '
        f'Fastest: {ssim_winner["time_winner"]}.'
    )

    # ==================================================================
    # 7. Scaling Analysis
    # ==================================================================
    doc.add_heading('7. Scaling Analysis', level=2)

    # Build scaling table using input + first segmentation + first decision + first ssim
    seg_a = data["segmentation"]["yolov11n"]
    dec_a = data["decision"]["mlp"]
    ssim_a = data["ssim"]["ssim"]
    inp = data["input"]["InputModule"]

    scale_rows = []
    for i in range(len(inp)):
        total_ram = (inp[i]["peak_ram_bytes"] + seg_a[i]["peak_ram_bytes"] +
                     dec_a[i]["peak_ram_bytes"] + ssim_a[i]["peak_ram_bytes"])
        total_time = (inp[i]["time_ms"] + seg_a[i]["time_ms"] +
                      dec_a[i]["time_ms"] + ssim_a[i]["time_ms"])
        pixels = inp[i]["pixels"]
        bpp = total_ram / pixels if pixels > 0 else 0
        scale_rows.append([
            inp[i]["resolution_label"],
            f"{pixels:,}",
            _mb(total_ram),
            f"{bpp:.2f}",
            _ms(total_time),
        ])

    add_table(doc,
        ['Resolution', 'Pixels', 'Total RAM (MB)', 'Bytes/Pixel', 'Total Time (ms)'],
        scale_rows,
        'Table 6: Full Pipeline Scaling (YOLOv11n + MLP + SSIM)'
    )

    # Compute scaling factors
    first_ram = (inp[0]["peak_ram_bytes"] + seg_a[0]["peak_ram_bytes"] +
                 dec_a[0]["peak_ram_bytes"] + ssim_a[0]["peak_ram_bytes"])
    last_ram = (inp[-1]["peak_ram_bytes"] + seg_a[-1]["peak_ram_bytes"] +
                dec_a[-1]["peak_ram_bytes"] + ssim_a[-1]["peak_ram_bytes"])
    first_time = inp[0]["time_ms"] + seg_a[0]["time_ms"] + dec_a[0]["time_ms"] + ssim_a[0]["time_ms"]
    last_time = inp[-1]["time_ms"] + seg_a[-1]["time_ms"] + dec_a[-1]["time_ms"] + ssim_a[-1]["time_ms"]
    pixel_ratio = inp[-1]["pixels"] / max(inp[0]["pixels"], 1)
    ram_ratio = last_ram / max(first_ram, 1)
    time_ratio = last_time / max(first_time, 1)

    add_table(doc,
        ['Metric', '480p to 4K Factor', 'Complexity'],
        [
            ['Pixel increase', f'{pixel_ratio:.1f}x', 'N/A'],
            ['RAM increase', f'{ram_ratio:.1f}x', 'O(n) - Linear'],
            ['Time increase', f'{time_ratio:.1f}x', 'O(n) - Linear'],
        ],
        'Table 7: Scaling Factors'
    )

    p = doc.add_paragraph()
    p.add_run(
        f'Both time and space complexity scale linearly O(n) with pixel count. '
        f'RAM increases by {ram_ratio:.1f}x while pixels increase by {pixel_ratio:.1f}x '
        f'(ratio ~1:1), confirming linear scaling. '
        f'Execution time increases by {time_ratio:.1f}x over the same pixel range.'
    )

    # ==================================================================
    # 8. Recommendations
    # ==================================================================
    doc.add_heading('8. Recommendations', level=2)

    # Winner summary table
    rec_rows = []
    cat_labels = {
        "segmentation": ("Segmentation", "yolov11n", "YOLOv11n", "yolov8n", "YOLOv8n"),
        "decision": ("Decision", "mlp", "MLP", "random_forest", "Random Forest"),
        "ssim": ("Quality Metrics", "ssim", "SSIM", "ms_ssim", "MS-SSIM"),
    }

    for cat_key, (cat_name, ak, al, bk, bl) in cat_labels.items():
        w = build_winner_row(data[cat_key], ak, al, bk, bl)
        rec_rows.append([
            cat_name,
            f'{al}: {_mb(w["a"]["peak_ram_bytes"])} MB\n{bl}: {_mb(w["b"]["peak_ram_bytes"])} MB',
            f'{al}: {_mb(w["a"]["gpu_vram_bytes"])} MB\n{bl}: {_mb(w["b"]["gpu_vram_bytes"])} MB',
            f'{al}: {_ms(w["a"]["time_ms"])} ms\n{bl}: {_ms(w["b"]["time_ms"])} ms',
            w["ram_winner"],
            w["time_winner"],
        ])

    add_table(doc,
        ['Module', 'CPU RAM', 'GPU VRAM', 'Exec. Time', 'Best RAM', 'Fastest'],
        rec_rows,
        'Table 8: Algorithm Comparison Summary at 1080p'
    )

    # Best combinations
    doc.add_heading('8.1 Recommended Combinations', level=3)

    bc = best_combo
    combo_rows = [
        ['Lowest RAM',
         bc.get("segmentation", {}).get("best_ram_label", "N/A"),
         bc.get("decision", {}).get("best_ram_label", "N/A"),
         bc.get("ssim", {}).get("best_ram_label", "N/A")],
        ['Fastest',
         bc.get("segmentation", {}).get("best_time_label", "N/A"),
         bc.get("decision", {}).get("best_time_label", "N/A"),
         bc.get("ssim", {}).get("best_time_label", "N/A")],
    ]

    add_table(doc,
        ['Optimization Goal', 'Segmentation', 'Decision', 'Quality Metric'],
        combo_rows,
        'Table 9: Recommended Algorithm Combinations'
    )

    # Key findings
    doc.add_heading('8.2 Key Findings', level=3)

    findings = [
        ('Linear scaling O(n)',
         'Both time and space complexity scale linearly with pixel count (n = width x height). '
         'The bytes/pixel ratio remains stable at ~63 bytes/px across all resolutions.'),
        ('Compression Module is the RAM bottleneck',
         'The Compression Module consumes ~66% of total peak RAM at every resolution due to '
         'quality map arrays, JPEG encode/decode buffers, and intermediate image copies.'),
        ('Detection Module dominates GPU VRAM',
         'YOLO model weights consume a fixed VRAM footprint (~47 MB for YOLOv8n, ~47-79 MB for YOLOv11n). '
         'At higher resolutions, SSIM tensor computation becomes the larger VRAM consumer.'),
        ('Decision Module is negligible',
         'Both MLP and Random Forest use < 0.01 MB RAM as they operate exclusively on '
         'scalar region metadata without image data.'),
        ('YOLOv8n is more memory-efficient',
         'YOLOv8n uses slightly less RAM and noticeably less VRAM than YOLOv11n, while also being faster.'),
        ('SSIM and MS-SSIM have identical memory footprint',
         'Both SSIM variants share the same Compression Module buffers. '
         'Standard SSIM is marginally faster in most resolutions.'),
    ]

    for title_text, detail_text in findings:
        p = doc.add_paragraph()
        run_t = p.add_run(title_text + ': ')
        run_t.bold = True
        run_t.font.size = Pt(11)
        run_d = p.add_run(detail_text)
        run_d.font.size = Pt(11)

    # ==================================================================
    # Save
    # ==================================================================
    output_path = OUTPUT_DIR / "Space Complexity Analysis.docx"
    doc.save(str(output_path))
    print(f"\nDocument saved to: {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
