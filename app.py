"""
app.py: PixVault desktop UI (Gradio).

    python app.py   ->  http://127.0.0.1:7860

All image logic lives in the ``pixvault`` package; this file only wires it
to Gradio widgets. Styling is in ``web/app.css``.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid
from pathlib import Path

import numpy as np

# Privacy: stop Gradio sending usage analytics to its servers.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402


def _configure_console_encoding() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue  # some consoles cannot be reconfigured; keep their encoding


_configure_console_encoding()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pixvault.analysis import (  # noqa: E402
    amplified_diff,
    annotate_dot_map,
    diff_stats,
    dot_map,
    format_diff_report,
    render_receipt,
)
from pixvault.config import load_settings, seal_key_from_env  # noqa: E402
from pixvault.face import get_default_extractor  # noqa: E402
from pixvault.hashing import format_verification_result, save_with_hash, verify_image  # noqa: E402
from pixvault.imaging import ImageLoadError, ensure_rgb_array, numpy_to_pil  # noqa: E402
from pixvault.service import STRENGTHS  # noqa: E402
from pixvault.service import protect_image as run_protection  # noqa: E402

logger = logging.getLogger("pixvault.app")
SETTINGS = load_settings()
OUTPUT_DIR = SETTINGS.output_dir
CSS = (Path(__file__).resolve().parent / "web" / "app.css").read_text(encoding="utf-8")

# ── registries: UI label -> package key ───────────────────────────────────────
PROTECTORS = {
    "🎭 Fawkes (Targeted Feature Cloak)": "fawkes",
    "🔑 LowKey (Smoothed Untargeted Attack)": "lowkey",
    "💄 AMT-GAN-style (Makeup-Region Perturbation)": "amt_gan",
    "🧠 Ulixes (Identity-Cluster Evasion)": "ulixes",
    "⚡ Combined (All 4, One Shared Budget)": "combined",
}

METHOD_DESCRIPTIONS = {
    "🎭 Fawkes (Targeted Feature Cloak)": (
        "FAWKES-STYLE CLOAK (Shan et al., USENIX Security 2020)\n"
        "Pulls the face embedding toward a different identity.\n"
        "Aim: poison recognisers trained on your scraped photos.\n"
        "Speed: medium | All faces in the photo are protected."
    ),
    "🔑 LowKey (Smoothed Untargeted Attack)": (
        "LOWKEY-STYLE ATTACK (Cherepanova et al., ICLR 2021)\n"
        "Pushes the embedding away from yours, with a blurred copy in the loss\n"
        "so it survives smoothing. The paper used a model ensemble; the default\n"
        "here is one model. Speed: slower (two branches per step)."
    ),
    "💄 AMT-GAN-style (Makeup-Region Perturbation)": (
        "AMT-GAN-INSPIRED (Hu et al., CVPR 2022), WITHOUT A GAN\n"
        "Targeted perturbation restricted to eyes, lips and cheeks,\n"
        "placed from facial landmarks. Fewer pixels change, so it is\n"
        "usually weaker than the whole-face methods at the same strength."
    ),
    "🧠 Ulixes (Identity-Cluster Evasion)": (
        "ULIXES-STYLE (Cilloni et al., PoPETs 2022)\n"
        "Triplet loss moves the embedding out of your identity cluster\n"
        "and toward an impostor direction.\n"
        "Speed: medium."
    ),
    "⚡ Combined (All 4, One Shared Budget)": (
        "COMBINED: Fawkes -> LowKey -> AMT-GAN-style -> Ulixes\n"
        "All stages share ONE pixel budget, so the image changes no more\n"
        "than a single method at the same strength.\n"
        "Speed: about 2x a single method."
    ),
}

STRENGTH_PRESETS = {
    "🟢 Low: max change 3/255 (fast, subtle)": "low",
    "🟡 Medium: max change 5/255 (recommended)": "medium",
    "🔴 High: max change 8/255 (stronger, may be visible)": "high",
    "💀 Maximum: max change 12/255 (often visible)": "maximum",
}
assert set(STRENGTH_PRESETS.values()) == set(STRENGTHS)


def get_extractor():
    """The shared face model (loaded once). Tests replace this with a stub."""
    return get_default_extractor(SETTINGS.device)


def _output_path(stem: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"{stem}_{uuid.uuid4().hex[:10]}.png"


def _face_region(arr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Box of the most confident face, padded by 15%, or None."""
    try:
        extractor = get_extractor()
        img = numpy_to_pil(arr)
        faces = extractor.detect_faces(img)
        if not faces:
            return None
        x1, y1, x2, y2 = extractor.region(faces[0], img.width, img.height)
        px, py = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
        return max(0, x1 - px), max(0, y1 - py), min(img.width, x2 + px), min(img.height, y2 + py)
    except Exception:
        logger.warning("face detection for the dot map failed; showing all changes", exc_info=True)
        return None


# Gradio 6 does not run <script> tags inside gr.HTML, so the sidebar
# navigation script is injected into the page <head> via launch(head=...).
# Click handling uses event delegation because Gradio renders after load.
NAV_JS = """
<script>
(function () {
  var order = ["protect", "verify", "diff", "intel", "threshold"];
  var crumbs = {protect: "Protect Image", verify: "Hash Verify", diff: "Diff Analysis",
                intel: "Intelligence", threshold: "Threshold Analysis"};
  function tabButtons() {
    var found = document.querySelectorAll('#pv-tabs [role="tab"]');
    return found.length ? found : document.querySelectorAll(".tabs > .tab-nav > button");
  }
  window.pvSwitch = function (id) {
    document.querySelectorAll(".pv-nav-item").forEach(function (el) {
      el.classList.toggle("active", el.dataset.tab === id);
    });
    var bc = document.getElementById("pv-breadcrumb-page");
    if (bc) bc.textContent = crumbs[id] || id;
    var idx = order.indexOf(id), tabs = tabButtons();
    if (idx >= 0 && tabs[idx]) tabs[idx].click();
  };
  document.addEventListener("click", function (event) {
    var item = event.target.closest && event.target.closest(".pv-nav-item");
    if (item) window.pvSwitch(item.dataset.tab);
  });
})();
</script>
"""


# ── handlers ─────────────────────────────────────────────────────────────────
def protect_image(input_image, method_name, strength_name, add_hash):
    try:
        arr = ensure_rgb_array(input_image)
    except ImageLoadError as exc:
        return None, None, f"[ ERROR ] {exc}", ""
    method = PROTECTORS[method_name]
    strength = STRENGTH_PRESETS[strength_name]
    try:
        result = run_protection(numpy_to_pil(arr), method, strength, device=SETTINGS.device, extractor=get_extractor())
    except Exception as exc:
        logger.exception("protection failed")
        return None, None, f"[ ERROR ] Protection failed: {exc}", ""

    out_path = _output_path(f"protected_{method}")
    hash_info = ""
    if add_hash:
        hr = save_with_hash(result.image, out_path, method=method, key=seal_key_from_env())
        out_path = Path(hr["saved_to"])
        signed = "signed (HMAC-SHA256)" if hr["seal"].get("signature") else "unsigned"
        hash_info = (
            "[ SHA-256 SEAL ]\n"
            f"{'-' * 40}\n"
            f"Pixel hash : {hr['pixel_hash'][:32]}\n"
            f"             {hr['pixel_hash'][32:]}\n"
            f"Seal       : {hr['hash_file']} ({signed})\n\n"
            "Keep the .sha256 file. Any later edit, re-compression or\n"
            "resize changes the hash; the VERIFY tab reports it."
        )
    else:
        out_path.write_bytes(_png_bytes(result.image))
    return str(out_path), str(out_path), result.report_text, hash_info


def _png_bytes(img) -> bytes:
    from pixvault.imaging import encode_png

    return encode_png(img)


def verify_hash(image_file, hash_file):
    if image_file is None:
        return "[ ERROR ] Upload an image to verify."
    image_path = getattr(image_file, "name", image_file)
    expected = None
    if hash_file is not None:
        try:
            expected = Path(getattr(hash_file, "name", hash_file)).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"[ ERROR ] Cannot read hash file: {exc}"
    result = verify_image(
        image_path,
        expected=expected,
        key=seal_key_from_env(),
        sidecar_path=None if expected else Path(str(image_path) + ".sha256"),
    )
    return format_verification_result(result)


def compare_images(orig_arr, prot_arr):
    if orig_arr is None or prot_arr is None:
        return None, "[ ERROR ] Upload both images."
    orig, prot = ensure_rgb_array(orig_arr), ensure_rgb_array(prot_arr)
    stats = diff_stats(orig, prot, threshold=0)
    return amplified_diff(orig, prot), format_diff_report(stats) + "\n\n  Delta map amplified x10."


def run_threshold_analysis(orig_arr, prot_arr, threshold):
    """Returns (original, protected, annotated dot map, stats text)."""
    if orig_arr is None or prot_arr is None:
        blank = np.zeros((300, 400, 3), dtype=np.uint8)
        return blank, blank, blank, "[ ERROR ] Upload both images first."
    orig, prot = ensure_rgb_array(orig_arr), ensure_rgb_array(prot_arr)
    stats = diff_stats(orig, prot, int(threshold))
    dots = dot_map(orig, prot, int(threshold), region=_face_region(orig))
    return orig, prot, annotate_dot_map(dots, stats), format_diff_report(stats)


def generate_receipt(orig_arr, prot_arr, threshold, method_label):
    if orig_arr is None or prot_arr is None:
        return None, None
    orig, prot = ensure_rgb_array(orig_arr), ensure_rgb_array(prot_arr)
    receipt = render_receipt(orig, prot, int(threshold), str(method_label or ""), region=_face_region(orig))
    out_path = _output_path("receipt")
    receipt.save(out_path, format="PNG")
    return np.asarray(receipt), str(out_path)


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER — injects the full app shell
# ═══════════════════════════════════════════════════════════════════════════════

HEADER = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700;800;900&family=Manrope:wght@200;300;400;500;600;700;800&family=JetBrains+Mono:wght@300;400;500;600;700&display=swap');
</style>



<!-- ── APP SHELL ── -->
<div id="pv-shell">

    <!-- SIDEBAR -->
    <nav id="pv-sidebar">

        <!-- Logo -->
        <div class="pv-logo-wrap">
            <div class="pv-logo">
                <div class="pv-logo-icon">🛡️</div>
                <div>
                    PixVault
                    <div class="pv-logo-sub">Face Privacy v2.0</div>
                </div>
            </div>
        </div>

        <!-- Nav items -->
        <div class="pv-nav">
            <div class="pv-nav-section">Defense</div>

            <div class="pv-nav-item active" data-tab="protect">
                <div class="pv-nav-icon">⚡</div>
                <div class="pv-nav-text">
                    <div class="pv-nav-label">Protect Image</div>
                    <div class="pv-nav-desc">Apply adversarial cloak</div>
                </div>
            </div>

            <div class="pv-nav-item" data-tab="verify">
                <div class="pv-nav-icon">🔐</div>
                <div class="pv-nav-text">
                    <div class="pv-nav-label">Hash Verify</div>
                    <div class="pv-nav-desc">Detect pixel changes</div>
                </div>
            </div>

            <div class="pv-nav-section">Analysis</div>

            <div class="pv-nav-item" data-tab="diff">
                <div class="pv-nav-icon">🔬</div>
                <div class="pv-nav-text">
                    <div class="pv-nav-label">Diff Analysis</div>
                    <div class="pv-nav-desc">Pixel-level comparison</div>
                </div>
            </div>

            <div class="pv-nav-item" data-tab="threshold">
                <div class="pv-nav-icon">🎯</div>
                <div class="pv-nav-text">
                    <div class="pv-nav-label">Threshold Analysis</div>
                    <div class="pv-nav-desc">Change mapping + receipt</div>
                </div>
            </div>

            <div class="pv-nav-section">Reference</div>

            <div class="pv-nav-item" data-tab="intel">
                <div class="pv-nav-icon">📚</div>
                <div class="pv-nav-text">
                    <div class="pv-nav-label">Intelligence</div>
                    <div class="pv-nav-desc">Methods & metrics</div>
                </div>
            </div>
        </div>

        <!-- Sidebar footer: system status -->
        <div class="pv-sidebar-footer">
            <div class="pv-system-status">
                <div class="pv-status-row">
                    <span class="pv-status-key">Engine</span>
                    <span class="pv-status-val">CPU</span>
                </div>
                <div class="pv-status-row">
                    <span class="pv-status-key">EOT</span>
                    <span class="pv-status-val"><span class="pv-dot"></span>Active</span>
                </div>
                <div class="pv-status-row">
                    <span class="pv-status-key">Model</span>
                    <span class="pv-status-val">FaceNet</span>
                </div>
                <div class="pv-status-row">
                    <span class="pv-status-key">Hash</span>
                    <span class="pv-status-val">SHA-256</span>
                </div>
            </div>
        </div>
    </nav>

    <!-- MAIN AREA -->
    <div id="pv-content">

        <!-- Top bar -->
        <div id="pv-topbar">
            <div class="pv-topbar-left">
                <div class="pv-breadcrumb">PixVault &nbsp;/&nbsp; <span id="pv-breadcrumb-page">Protect Image</span></div>
            </div>
            <div class="pv-topbar-right">
                <div class="pv-chip online"><span style="width:6px;height:6px;border-radius:50%;background:#00e5c3;box-shadow:0 0 6px #00e5c3;display:inline-block;"></span>System Online</div>
                <div class="pv-chip">4 Methods</div>
                <div class="pv-chip">100% Local</div>
            </div>
        </div>

        <!-- PAGE content goes here (Gradio renders below) -->
        <div id="pv-page">
"""

FOOTER = """
        </div><!-- /pv-page -->
    </div><!-- /pv-content -->
</div><!-- /pv-shell -->
"""

# ─────────────────────────────────────────────────────────────────────────────


def pv_page_header(eyebrow, title, desc):
    return f"""
    <div class="pv-page-header pv-anim-up">
        <div class="pv-page-eyebrow">{eyebrow}</div>
        <div class="pv-page-title">{title}</div>
        <div class="pv-page-desc">{desc}</div>
    </div>
    """


def pv_section(label):
    return f'<div class="pv-section">{label}</div>'


def pv_card_title(text):
    return f'<div class="pv-card-title">{text}</div>'


# ═══════════════════════════════════════════════════════════════════════════════
#  BUILD UI
# ═══════════════════════════════════════════════════════════════════════════════
with gr.Blocks(title="PixVault: Face Privacy", analytics_enabled=False) as demo:
    gr.HTML(HEADER)

    with gr.Tabs(elem_id="pv-tabs"):
        # ══════════════════════════════════════════════
        # PAGE 1 — PROTECT IMAGE
        # ══════════════════════════════════════════════
        with gr.Tab("Protect"):
            gr.HTML(
                pv_page_header(
                    "01 / Defense",
                    "Protect Your Image",
                    "Add a small, bounded adversarial perturbation to the faces in a portrait. It is meant to push face-recognition embeddings away from your identity; how well it transfers to other models is measured, not promised.",
                )
            )

            # Stats bar
            gr.HTML("""
            <div class="pv-stat-grid pv-anim-up-1">
                <div class="pv-stat-cell">
                    <div class="pv-stat-num">4</div>
                    <div class="pv-stat-lbl">Attack Layers</div>
                </div>
                <div class="pv-stat-cell">
                    <div class="pv-stat-num">&lt;5%</div>
                    <div class="pv-stat-lbl">Pixel Change</div>
                </div>
                <div class="pv-stat-cell">
                    <div class="pv-stat-num">&gt;95</div>
                    <div class="pv-stat-lbl">SSIM Score</div>
                </div>
                <div class="pv-stat-cell">
                    <div class="pv-stat-num">EOT</div>
                    <div class="pv-stat-lbl">Hardened</div>
                </div>
            </div>
            """)

            with gr.Row(equal_height=False, elem_classes=["pv-anim-up-2"]):
                # LEFT COLUMN — controls
                with gr.Column(scale=4, min_width=320):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Upload Target Image"))
                    input_img = gr.Image(
                        label="",
                        type="numpy",
                        height=260,
                        show_label=False,
                    )
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Choose Protection Method"))
                    method_dropdown = gr.Dropdown(
                        label="Algorithm",
                        choices=list(PROTECTORS.keys()),
                        value=list(PROTECTORS.keys())[0],
                    )
                    method_info = gr.Textbox(
                        label="Details",
                        value=METHOD_DESCRIPTIONS[list(PROTECTORS.keys())[0]],
                        interactive=False,
                        lines=4,
                        max_lines=4,
                    )
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Attack Strength"))
                    strength_radio = gr.Radio(
                        label="",
                        choices=list(STRENGTH_PRESETS.keys()),
                        value=list(STRENGTH_PRESETS.keys())[1],
                        show_label=False,
                    )
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Integrity Options"))
                    add_hash_check = gr.Checkbox(
                        label="Save a SHA-256 integrity seal (.sha256 file next to the PNG)",
                        value=True,
                    )
                    protect_btn = gr.Button("⚡  Run Protection", variant="primary", size="lg")
                    gr.HTML("</div>")

                # RIGHT COLUMN — output
                with gr.Column(scale=6, min_width=380):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Protected Output"))
                    output_img = gr.Image(
                        label="",
                        type="filepath",
                        height=300,
                        show_label=False,
                    )
                    download_btn = gr.File(label="Download Protected File")
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Protection Report"))
                    with gr.Accordion("Metrics & Accuracy", open=True):
                        metrics_box = gr.Textbox(
                            label="",
                            lines=11,
                            max_lines=11,
                            interactive=False,
                            show_label=False,
                        )
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("SHA-256 Integrity Log"))
                    hash_box = gr.Textbox(
                        label="",
                        lines=7,
                        max_lines=7,
                        interactive=False,
                        show_label=False,
                    )
                    gr.HTML("</div>")

            method_dropdown.change(
                fn=lambda m: METHOD_DESCRIPTIONS[m],
                inputs=method_dropdown,
                outputs=method_info,
            )
            protect_btn.click(
                fn=protect_image,
                inputs=[input_img, method_dropdown, strength_radio, add_hash_check],
                outputs=[output_img, download_btn, metrics_box, hash_box],
            )

        # ══════════════════════════════════════════════
        # PAGE 2 — HASH VERIFY
        # ══════════════════════════════════════════════
        with gr.Tab("Verify"):
            gr.HTML(
                pv_page_header(
                    "02 / Detection",
                    "Verify Image Integrity",
                    "Upload an image with its SHA-256 seal to check whether its pixels changed since it was protected.",
                )
            )

            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Upload Files"))
                    verify_image_input = gr.File(
                        label="Image to Verify (.jpg / .png)",
                        file_types=["image"],
                    )
                    verify_hash_input = gr.File(
                        label="Hash Sidecar (.sha256) — optional",
                        file_types=[".sha256", ".json"],
                    )
                    verify_btn = gr.Button("🔍  Run Integrity Scan", variant="primary", size="lg")
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Result Key"))
                    gr.HTML("""
                    <div class="pv-legend">
                        <div class="pv-legend-item">
                            <span class="pv-badge pv-badge-green">✅ Unchanged</span>
                            Pixels match the sealed hash
                        </div>
                        <div class="pv-legend-item">
                            <span class="pv-badge pv-badge-red">🚨 Modified</span>
                            Hash mismatch: edited, re-compressed, resized or replaced
                        </div>
                        <div class="pv-legend-item">
                            <span class="pv-badge pv-badge-amber">⚠️ Unknown</span>
                            No reference hash to compare against
                        </div>
                    </div>
                    """)
                    gr.HTML("</div>")

                with gr.Column(scale=6, min_width=380):
                    gr.HTML('<div class="pv-card" style="height:100%;">')
                    gr.HTML(pv_card_title("Scan Output"))
                    verify_result = gr.Textbox(
                        label="",
                        lines=18,
                        max_lines=18,
                        interactive=False,
                        show_label=False,
                    )
                    gr.HTML("</div>")

            verify_btn.click(
                fn=verify_hash,
                inputs=[verify_image_input, verify_hash_input],
                outputs=verify_result,
            )

        # ══════════════════════════════════════════════
        # PAGE 3 — DIFF ANALYSIS
        # ══════════════════════════════════════════════
        with gr.Tab("Diff"):
            gr.HTML(
                pv_page_header(
                    "03 / Analysis",
                    "Pixel Diff Analysis",
                    "Compare original vs. protected images at the pixel level. Delta map amplifies differences ×10 so that small perturbations become visible.",
                )
            )

            gr.HTML('<div class="pv-card pv-anim-up-1">')
            gr.HTML(pv_card_title("Image Comparison"))
            with gr.Row(equal_height=True):
                compare_orig = gr.Image(label="Original Image", type="numpy", height=320)
                compare_prot = gr.Image(label="Protected Image", type="numpy", height=320)
                compare_diff = gr.Image(label="Delta Map  (×10 amp)", type="numpy", height=320)
            gr.HTML("</div><br>")

            compare_btn = gr.Button("📊  Run Diff Analysis", variant="primary", size="lg")

            gr.HTML('<div class="pv-card pv-anim-up-2" style="margin-top:20px;">')
            gr.HTML(pv_card_title("Analysis Report"))
            compare_metrics = gr.Textbox(
                label="",
                lines=9,
                max_lines=9,
                interactive=False,
                show_label=False,
            )
            gr.HTML("</div>")

            compare_btn.click(
                fn=compare_images,
                inputs=[compare_orig, compare_prot],
                outputs=[compare_diff, compare_metrics],
            )

        # ══════════════════════════════════════════════
        # PAGE 4 — INTELLIGENCE
        # ══════════════════════════════════════════════
        with gr.Tab("Intel"):
            gr.HTML(
                pv_page_header(
                    "04 / Reference",
                    "Attack Intelligence",
                    "Research behind each protection method, supporting systems, and how to read quality metrics.",
                )
            )

            gr.HTML("""
            <div class="pv-intel-grid pv-anim-up-1">
                <div class="pv-intel-card">
                    <div class="pv-ic-num">Method 01</div>
                    <span class="pv-ic-icon">🎭</span>
                    <div class="pv-ic-title">Fawkes</div>
                    <div class="pv-ic-sub">Data Poisoning Cloak</div>
                    <div class="pv-ic-body">PGD optimization computes an invisible cloak shifting face embeddings away from your true identity. A model trained on cloaked photos can learn <em>wrong features</em> for you. Optimised with momentum PGD (MI-FGSM) under a strict per-pixel budget. Recognisers trained later or trained robustly can still defeat it (Radiya-Dixit et al., 2022).</div>
                    <div class="pv-ic-key">→ Aims to poison training on scraped photos</div>
                </div>
                <div class="pv-intel-card">
                    <div class="pv-ic-num">Method 02</div>
                    <span class="pv-ic-icon">🔑</span>
                    <div class="pv-ic-title">LowKey</div>
                    <div class="pv-ic-sub">Smooth Transferable Attack</div>
                    <div class="pv-ic-body">Untargeted attack with a Gaussian-smoothed copy of the image inside the loss, so it survives blurring. The paper attacked an ensemble of models and reported results against commercial APIs; this single-model version has not been tested against them.</div>
                    <div class="pv-ic-key">→ Measure transfer with the evaluation CLI</div>
                </div>
                <div class="pv-intel-card">
                    <div class="pv-ic-num">Method 03</div>
                    <span class="pv-ic-icon">💄</span>
                    <div class="pv-ic-title">AMT-GAN</div>
                    <div class="pv-ic-sub">Adversarial Makeup Regions</div>
                    <div class="pv-ic-body">Targeted perturbation restricted to eyes, lips and cheeks, placed from facial landmarks. Inspired by AMT-GAN, but there is no GAN or makeup transfer here, and changing fewer pixels usually means weaker protection.</div>
                    <div class="pv-ic-key">→ Localised changes in facial feature zones</div>
                </div>
                <div class="pv-intel-card">
                    <div class="pv-ic-num">Method 04</div>
                    <span class="pv-ic-icon">🧠</span>
                    <div class="pv-ic-title">Ulixes</div>
                    <div class="pv-ic-sub">Embedding Cluster Attack</div>
                    <div class="pv-ic-body">Triplet loss moves the embedding out of the cluster formed by your photos and toward an impostor direction, so clustering is less likely to group it with your other pictures.</div>
                    <div class="pv-ic-key">→ Targets identity clustering</div>
                </div>
            </div>

            <div class="pv-intel-grid pv-anim-up-2">
                <div class="pv-intel-card">
                    <div class="pv-ic-num">System 05</div>
                    <span class="pv-ic-icon">🔄</span>
                    <div class="pv-ic-title">EOT</div>
                    <div class="pv-ic-sub">Expectation Over Transformations — Athalye et al. 2018</div>
                    <div class="pv-ic-body">The loss is averaged over 8 random transforms per step: rotation, zoom, shift, flip, brightness, contrast, blur, down-scaling, a differentiable JPEG and noise. This makes the protection hold up better after re-compression and resizing; measure it with the evaluation CLI.</div>
                    <div class="pv-ic-key">→ Built for re-compression and resizing</div>
                </div>
                <div class="pv-intel-card">
                    <div class="pv-ic-num">System 06</div>
                    <span class="pv-ic-icon">🔒</span>
                    <div class="pv-ic-title">SHA-256 Seal</div>
                    <div class="pv-ic-sub">Cryptographic Integrity System</div>
                    <div class="pv-ic-body">SHA-256 of the pixels of a lossless PNG, stored in a <code>.sha256</code> seal file (optionally HMAC-signed). Any change, including re-compression, gives a different hash: it shows the image was altered, not how or by whom.</div>
                    <div class="pv-ic-key">→ 1 pixel changed = mismatch reported</div>
                </div>
            </div>

            <div class="pv-card pv-anim-up-3">
                <div class="pv-card-title">Quality Metrics Reference</div>
                <table style="width:100%;border-collapse:collapse;margin-top:8px;">
                    <thead>
                        <tr style="border-bottom:1px solid rgba(255,255,255,0.06);">
                            <th style="font-family:'Fira Code',monospace;font-size:10px;letter-spacing:0.18em;text-transform:uppercase;color:rgba(255,255,255,0.2);padding:10px 16px;text-align:left;font-weight:400;">Metric</th>
                            <th style="font-family:'Fira Code',monospace;font-size:10px;letter-spacing:0.18em;text-transform:uppercase;color:rgba(255,255,255,0.2);padding:10px 16px;text-align:left;font-weight:400;">What It Measures</th>
                            <th style="font-family:'Fira Code',monospace;font-size:10px;letter-spacing:0.18em;text-transform:uppercase;color:rgba(255,255,255,0.2);padding:10px 16px;text-align:left;font-weight:400;">Target</th>
                            <th style="font-family:'Fira Code',monospace;font-size:10px;letter-spacing:0.18em;text-transform:uppercase;color:rgba(255,255,255,0.2);padding:10px 16px;text-align:left;font-weight:400;">Interpretation</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:#e8ff47;padding:12px 16px;font-weight:600;">SSIM</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.5);padding:12px 16px;">Visual similarity (0–1)</td>
                            <td style="font-family:'Fira Code',monospace;font-size:12px;color:#00e5c3;padding:12px 16px;">&gt; 0.95</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.4);padding:12px 16px;">Near 1.0 = identical to human eye</td>
                        </tr>
                        <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:#e8ff47;padding:12px 16px;font-weight:600;">PSNR</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.5);padding:12px 16px;">Image quality (dB)</td>
                            <td style="font-family:'Fira Code',monospace;font-size:12px;color:#00e5c3;padding:12px 16px;">&gt; 40 dB</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.4);padding:12px 16px;">Above 40 dB = effectively lossless</td>
                        </tr>
                        <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:#e8ff47;padding:12px 16px;font-weight:600;">Cosine Sim.</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.5);padding:12px 16px;">Embedding match</td>
                            <td style="font-family:'Fira Code',monospace;font-size:12px;color:#00e5c3;padding:12px 16px;">&lt; 0.40</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.4);padding:12px 16px;">Lower = less recognizable to AI</td>
                        </tr>
                        <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:#e8ff47;padding:12px 16px;font-weight:600;">Embed. Shift</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.5);padding:12px 16px;">Feature displacement %</td>
                            <td style="font-family:'Fira Code',monospace;font-size:12px;color:#00e5c3;padding:12px 16px;">&gt; 50%</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.4);padding:12px 16px;">Higher = stronger embedding disruption</td>
                        </tr>
                        <tr>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:#e8ff47;padding:12px 16px;font-weight:600;">Result</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.5);padding:12px 16px;">Overall verdict</td>
                            <td style="font-family:'Fira Code',monospace;font-size:12px;color:#00e5c3;padding:12px 16px;">BELOW THRESHOLD</td>
                            <td style="font-family:'Sora',sans-serif;font-size:13px;color:rgba(255,255,255,0.4);padding:12px 16px;">The surrogate model no longer matches the face (white-box only)</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            """)

        # ══════════════════════════════════════════════
        # PAGE 5 — THRESHOLD ANALYSIS
        # ══════════════════════════════════════════════
        with gr.Tab("Threshold"):
            gr.HTML(
                pv_page_header(
                    "05 / Analysis",
                    "Threshold Analysis",
                    "Map exactly which pixels changed and by how much. Generate a printable receipt for judges with full statistics and a verdict.",
                )
            )

            with gr.Row(equal_height=False):
                # LEFT — inputs
                with gr.Column(scale=4, min_width=300):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Upload Images"))
                    th_orig = gr.Image(label="Original Image", type="numpy", height=220)
                    th_prot = gr.Image(label="Protected Image", type="numpy", height=220)
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Analysis Settings"))
                    threshold_slider = gr.Slider(
                        label="Pixel Change Threshold  (L∞ per channel)",
                        minimum=1,
                        maximum=50,
                        value=5,
                        step=1,
                        info="Pixels changed more than this value are highlighted",
                    )
                    method_label_box = gr.Textbox(
                        label="Method Label for Receipt",
                        value="Combined (All 4 Methods)",
                        placeholder="e.g. Fawkes + LowKey + AMT-GAN + Ulixes",
                        lines=1,
                    )
                    with gr.Row():
                        analyze_btn = gr.Button("🎯  Analyze", variant="primary", size="lg")
                        receipt_btn = gr.Button("🖨️  Receipt", variant="secondary", size="lg")
                    gr.HTML("</div>")

                # RIGHT — outputs
                with gr.Column(scale=6, min_width=400):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Visual Output"))
                    with gr.Row(equal_height=True):
                        th_orig_marked = gr.Image(label="Original (Clean)", type="numpy", height=220)
                        th_prot_marked = gr.Image(label="Protected (Clean)", type="numpy", height=220)
                    th_heatmap = gr.Image(
                        label="Pixel Change Map  (Green=decreased · Red=increased · Black=unchanged)",
                        type="numpy",
                        height=200,
                    )
                    gr.HTML("</div><br>")

                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Statistics Report"))
                    th_stats = gr.Textbox(
                        label="",
                        lines=18,
                        max_lines=18,
                        interactive=False,
                        show_label=False,
                    )
                    gr.HTML("</div>")

            gr.HTML('<div class="pv-divider"></div>')

            gr.HTML(pv_section("COMPARISON RECEIPT"))
            with gr.Row():
                with gr.Column(scale=5):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Receipt Preview"))
                    receipt_preview = gr.Image(
                        label="",
                        type="numpy",
                        height=380,
                        interactive=False,
                        show_label=False,
                    )
                    gr.HTML("</div>")
                with gr.Column(scale=5):
                    gr.HTML('<div class="pv-card">')
                    gr.HTML(pv_card_title("Download"))
                    receipt_download = gr.File(label="Download Receipt (.png)")
                    gr.HTML("""
                    <br>
                    <ul class="pv-receipt-list">
                        <li>Original, protected &amp; heatmap thumbnails</li>
                        <li>Full pixel statistics — changed / unchanged / %</li>
                        <li>Per-channel mean difference (R, G, B)</li>
                        <li>SSIM + PSNR image quality scores</li>
                        <li>Pixel modification distribution bar</li>
                        <li>Technical interpretation for judges</li>
                        <li>Verdict box + timestamp + method used</li>
                    </ul>
                    """)
                    gr.HTML("</div>")

            analyze_btn.click(
                fn=run_threshold_analysis,
                inputs=[th_orig, th_prot, threshold_slider],
                outputs=[th_orig_marked, th_prot_marked, th_heatmap, th_stats],
            )
            receipt_btn.click(
                fn=generate_receipt,
                inputs=[th_orig, th_prot, threshold_slider, method_label_box],
                outputs=[receipt_preview, receipt_download],
            )
            threshold_slider.change(
                fn=run_threshold_analysis,
                inputs=[th_orig, th_prot, threshold_slider],
                outputs=[th_orig_marked, th_prot_marked, th_heatmap, th_stats],
            )

    gr.HTML(FOOTER)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    demo.launch(
        server_name=SETTINGS.host,
        server_port=int(os.environ.get("PIXVAULT_GRADIO_PORT", "7860")),
        share=False,
        show_error=True,
        css=CSS,
        theme=gr.themes.Base(),
        head=NAV_JS,
    )
