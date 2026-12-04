"""Vehicle Vision - deteksi & klasifikasi kendaraan (YOLOv8 + Streamlit).

Tampilan: kuning-hitam, font Poppins, kontras tinggi (WCAG AA).
Fitur interaktif: mode cepat (preset), filter kelas, mode tampilan gambar,
sorot kendaraan dengan klik baris tabel, input kamera, hasil deteksi di-cache.
"""
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

# =====================================================================
# KONFIGURASI  (edit bagian ini sesuai proyek kalian)
# =====================================================================
APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "best.pt"          # taruh bobot hasil training di sini
APP_TITLE = "Vehicle Vision"
APP_SUBTITLE = "Deteksi & klasifikasi kendaraan pada gambar menggunakan YOLOv8"
DATASET_NAME = "Vehicle Detection (Roboflow Universe, lynkeus03, CC BY 4.0)"  # <-- edit
DATASET_SOURCE = "https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs"  # <-- edit
DATASET_NOTE = "Data dibagi ulang 80/10/10 (train/val/test), dikelompokkan per gambar sumber."  # <-- edit
MODEL_NAME = "YOLOv8 (fine-tuned dari bobot COCO)"                           # <-- edit
DEFAULT_IMGSZ = 640                       # samakan dengan imgsz final saat training
MAX_SIDE = 1920                           # gambar lebih besar akan dikecilkan

# Warna kotak deteksi: berbeda satu sama lain & tetap terlihat di foto terang/gelap
PALETTE = ["#FFC700", "#2563EB", "#16A34A", "#E11D48",
           "#9333EA", "#F97316", "#0891B2", "#DB2777"]
LABEL_ID = {
    "bus": "Bus", "car": "Mobil", "motorcycle": "Motor", "motorbike": "Motor",
    "truck": "Truk", "microbus": "Microbus", "pickup-van": "Pickup / Van",
}
ICON = {
    "bus": "🚌", "car": "🚗", "motorcycle": "🏍️", "motorbike": "🏍️",
    "truck": "🚚", "microbus": "🚐", "pickup-van": "🛻",
}
SIZES = [320, 480, 640, 800, 960, 1280]
_BALANCED_SIZE = DEFAULT_IMGSZ if DEFAULT_IMGSZ in SIZES else 640
PRESETS = {
    "Cepat": dict(conf=0.35, iou=0.50, imgsz=480,
                  note="Lebih ringan. Cocok untuk foto jelas dengan kendaraan besar."),
    "Seimbang": dict(conf=0.25, iou=0.45, imgsz=_BALANCED_SIZE,
                     note="Pengaturan bawaan untuk kebanyakan foto."),
    "Teliti": dict(conf=0.15, iou=0.45, imgsz=960,
                   note="Lebih lambat. Menangkap kendaraan kecil atau jauh."),
}

st.set_page_config(page_title=f"{APP_TITLE} • Deteksi Kendaraan", page_icon="🚗",
                   layout="wide", initial_sidebar_state="expanded")

# =====================================================================
# STYLE  (kuning #FFC700 · hitam #141414 · putih · abu #F5F5F5)
# Kontras: teks hitam di atas kuning/putih, teks putih di atas hitam.
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root{--ink:#141414;--ink-2:#4A4A4A;--paper:#FFFFFF;--mist:#F5F5F5;--line:#E3E3E3;--y:#FFC700}

/* ---- dasar ---- */
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-icons){
  font-family:'Poppins',sans-serif}
.stApp{background:var(--paper);color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1180px;padding:1rem 1.5rem 3rem}
[data-testid="stSidebar"]{background:var(--mist);border-right:1px solid var(--line)}
[data-testid="stCaptionContainer"]{color:var(--ink-2) !important;opacity:1 !important}
[data-testid="stImage"] img{border-radius:14px;border:1px solid var(--line)}
a{color:var(--ink)}
button:focus-visible,[role="tab"]:focus-visible,a:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{transition:none !important}}

/* ---- navigasi & hero ---- */
.nav{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.4rem 0 1rem}
.brand{display:flex;align-items:center;gap:.6rem;font-weight:700;font-size:1.15rem;color:var(--ink)}
.logo{width:34px;height:34px;border-radius:50%;background:var(--y);display:inline-grid;place-items:center}
.logo::after{content:"";width:12px;height:12px;border-radius:50%;background:var(--ink)}
.status{display:inline-flex;align-items:center;gap:.5rem;padding:.35rem .9rem;border-radius:999px;
  background:var(--mist);border:1px solid var(--line);font-size:.85rem;font-weight:500;color:var(--ink)}
.status i{width:9px;height:9px;border-radius:50%;background:#16A34A;display:inline-block}
.hero{display:grid;grid-template-columns:1.05fr .95fr;gap:2rem;align-items:center;padding:.8rem 0 1.6rem}
.stApp .hero h1{margin:0;padding:.1rem 0 .1rem 1rem;border-left:6px solid var(--y);
  font-size:clamp(1.9rem,4.2vw,3rem);line-height:1.15;font-weight:700;letter-spacing:-.02em;color:var(--ink)}
.stApp .hero p.lead{margin:1.1rem 0 0;max-width:46ch;font-size:1.05rem;line-height:1.7;color:var(--ink-2)}
.badges,.chips{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1.1rem}
.badge,.chip{padding:.3rem .85rem;border-radius:999px;background:var(--mist);border:1px solid var(--line);
  font-size:.82rem;font-weight:500;color:var(--ink)}
.stApp a.cta{display:inline-block;margin-top:1.5rem;padding:.8rem 1.8rem;border-radius:999px;
  background:var(--ink);color:#fff;font-weight:600;text-decoration:none;transition:background .15s,color .15s}
.stApp a.cta:hover{background:var(--y);color:var(--ink)}
.hero-art{background:var(--y);border-radius:24px;padding:1.4rem 1.4rem 1.2rem}
.hero-art svg{display:block;width:100%;height:auto}
@media (max-width:820px){.hero{grid-template-columns:1fr}}

/* ---- judul seksi ---- */
.stApp h2.sec{margin:2rem 0 .3rem;padding:0;font-size:1.6rem;font-weight:700;letter-spacing:-.01em;color:var(--ink)}
.stApp h2.sec::after{content:"";display:block;width:48px;height:5px;border-radius:3px;background:var(--y);margin-top:.5rem}
.stApp p.sec-sub{margin:.6rem 0 1rem;max-width:62ch;line-height:1.65;color:var(--ink-2)}

/* ---- tab (pil) ---- */
.stTabs [data-baseweb="tab-list"]{gap:.5rem;border-bottom:0;padding:.25rem 0}
.stTabs [data-baseweb="tab"]{height:auto;padding:.55rem 1.3rem;border-radius:999px;background:var(--mist);color:var(--ink)}
.stTabs [data-baseweb="tab"]:hover{background:#E8E8E8}
.stTabs [data-baseweb="tab"] p{margin:0;font-weight:600;color:inherit}
.stTabs [data-baseweb="tab"][aria-selected="true"]{background:var(--y);color:var(--ink)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}

/* ---- panel gelap "Mulai deteksi" ---- */
.st-key-booking{position:relative;overflow:hidden;background:#141414;border-radius:24px;
  padding:2.2rem 2.2rem 3.8rem !important}
.st-key-booking::after{content:"";position:absolute;left:0;right:0;bottom:0;height:22px;
  background:repeating-conic-gradient(#141414 0% 25%, #FFC700 0% 50%) 0 0/22px 22px}
.st-key-booking *{color:#fff}
.stApp .st-key-booking h2{margin:0 0 .6rem;padding:0;font-size:1.7rem;font-weight:700;color:#fff}
.stApp .st-key-booking p.lead{margin:0;line-height:1.7;color:#D6D6D6;max-width:44ch}
.st-key-booking .chip{background:#2B2B2B;border-color:#454545;color:#fff}
.st-key-booking [data-testid="stFileUploaderDropzone"]{background:#242424;border:2px dashed var(--y);border-radius:16px}
.st-key-booking [data-testid="stFileUploaderDropzone"] button,
.st-key-booking [data-testid="stCameraInput"] button{background:var(--y);border:0;border-radius:999px;font-weight:600}
.st-key-booking [data-testid="stFileUploaderDropzone"] button *,
.st-key-booking [data-testid="stCameraInput"] button *{color:var(--ink)}
.st-key-booking .stButton button{background:transparent;border:2px solid #fff;border-radius:999px;font-weight:600}
.st-key-booking .stButton button:hover{background:var(--y);border-color:var(--y)}
.st-key-booking .stButton button:hover *{color:var(--ink)}
.st-key-booking button:focus-visible{outline:3px solid var(--y)}

/* ---- tombol ---- */
.stDownloadButton button,[data-testid="stSidebar"] .stButton button{background:var(--ink);border:2px solid var(--ink);
  border-radius:999px;padding:.55rem 1.3rem;font-weight:600}
.stDownloadButton button *,[data-testid="stSidebar"] .stButton button *{color:#fff}
.stDownloadButton button:hover,[data-testid="stSidebar"] .stButton button:hover{background:var(--y);border-color:var(--ink)}
.stDownloadButton button:hover *,[data-testid="stSidebar"] .stButton button:hover *{color:var(--ink)}
.side-title{font-size:1.1rem;font-weight:700;margin:.2rem 0 .6rem;color:var(--ink)}

/* ---- kartu statistik ---- */
.stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.9rem;margin:1rem 0 1.4rem}
.stat{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1rem 1.1rem;
  box-shadow:0 6px 18px rgba(20,20,20,.06)}
.stat .ico{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;font-size:1.3rem;
  background:var(--mist);border:3px solid var(--c,#FFC700);margin-bottom:.7rem}
.stat .n{font-size:2rem;font-weight:700;line-height:1.1;color:var(--ink)}
.stat .l{font-size:.88rem;font-weight:500;color:var(--ink-2);margin-top:.2rem}
.stat.total{background:var(--y);border-color:var(--y)}
.stat.total .ico{background:#fff;border-color:var(--ink)}
.stat.total .l{color:var(--ink)}
.stat.zero .n{color:#6B6B6B}

/* ---- langkah & info ---- */
.step-grid,.info-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem;margin-top:1rem}
.step{background:var(--mist);border-radius:16px;padding:1.2rem 1.3rem}
.step .no{width:36px;height:36px;border-radius:50%;background:var(--y);display:grid;place-items:center;
  font-weight:700;color:var(--ink);margin-bottom:.7rem}
.step b{display:block;font-size:1rem;margin-bottom:.25rem;color:var(--ink)}
.step span{font-size:.92rem;line-height:1.6;color:var(--ink-2)}
.info{border:1px solid var(--line);border-radius:16px;padding:1.2rem 1.3rem;background:#fff}
.stApp .info h4{margin:0 0 .4rem;padding:0;font-size:1rem;font-weight:600;color:var(--ink)}
.info p,.info li{font-size:.93rem;line-height:1.65;color:var(--ink-2);margin:0}
.info ul{margin:0;padding-left:1.1rem}
.info a{font-weight:600;text-decoration:underline;text-decoration-color:var(--y);text-decoration-thickness:3px}

/* ---- footer ---- */
.footer{margin-top:3rem;background:#141414;border-radius:24px;padding:1.6rem 2rem;display:flex;flex-wrap:wrap;
  gap:1rem;justify-content:space-between;align-items:center}
.footer .brand{color:#fff}
.footer p{margin:0;max-width:60ch;font-size:.88rem;line-height:1.6;color:#D6D6D6}
</style>
"""

HERO_SVG = (
    '<svg viewBox="0 0 380 210" xmlns="http://www.w3.org/2000/svg" role="img" '
    'aria-label="Ilustrasi mobil dengan kotak deteksi">'
    '<rect x="30" y="44" width="320" height="146" rx="6" fill="none" stroke="#141414" '
    'stroke-width="4" stroke-dasharray="14 8"/>'
    '<rect x="30" y="12" width="136" height="32" rx="6" fill="#141414"/>'
    '<text x="44" y="34" font-family="Poppins,sans-serif" font-size="15" font-weight="600" '
    'fill="#FFFFFF">Mobil 96%</text>'
    '<path d="M44 148v-22c0-12 9-17 22-20l40-8c14-20 36-32 62-32h56c24 0 44 12 60 34l30 8'
    'c14 4 22 10 22 22v18z" fill="#141414"/>'
    '<path d="M118 98q10-18 34-20h30v20z" fill="#FFFFFF"/>'
    '<path d="M196 78h26q20 2 32 20h-58z" fill="#FFFFFF"/>'
    '<rect x="324" y="118" width="12" height="8" rx="2" fill="#FFC700"/>'
    '<circle cx="108" cy="150" r="26" fill="#141414" stroke="#FFC700" stroke-width="6"/>'
    '<circle cx="108" cy="150" r="9" fill="#FFFFFF"/>'
    '<circle cx="272" cy="150" r="26" fill="#141414" stroke="#FFC700" stroke-width="6"/>'
    '<circle cx="272" cy="150" r="9" fill="#FFFFFF"/>'
    '</svg>'
)


def md(html: str):
    """Render HTML mentah (satu blok tanpa baris kosong / indentasi 4 spasi)."""
    st.markdown(html, unsafe_allow_html=True)


md(CSS)


# =====================================================================
# FUNGSI BANTU
# =====================================================================
def pretty(name: str) -> str:
    return LABEL_ID.get(name, name.replace("-", " ").replace("_", " ").title())


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def ink_for(hex_color: str):
    """Warna teks (hitam/putih) dengan kontras terbaik di atas warna latar."""
    r, g, b = hex_to_rgb(hex_color)
    return (20, 20, 20) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)


@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    return YOLO(path)


def decode_image(data: bytes) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


@st.cache_data(show_spinner=False, max_entries=16)
def run_detection(data: bytes, conf: float, iou: float, imgsz: int):
    """Inferensi sekali per (gambar, pengaturan). Filter kelas dilakukan setelahnya."""
    rgb = np.array(decode_image(data))
    model = load_model(str(MODEL_PATH))
    t0 = time.perf_counter()
    # Ultralytics mengharapkan array numpy berformat BGR
    res = model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), conf=conf, iou=iou,
                        imgsz=imgsz, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    b = res.boxes
    if len(b):
        return (rgb, b.xyxy.cpu().numpy(), b.cls.int().cpu().numpy(),
                b.conf.cpu().numpy(), ms)
    return rgb, np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0), ms


def _box(img, box, color_hex, text, thick, scale, t_thick):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
    col = hex_to_rgb(color_hex)
    # garis luar gelap + garis warna kelas -> terlihat di latar terang maupun gelap
    cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), thick + 2, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
    if text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, scale, t_thick)
        ty1 = max(0, y1 - th - base - 6)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 8, ty1 + th + base + 6), col, -1)
        cv2.putText(img, text, (x1 + 4, ty1 + th + 2), font, scale,
                    ink_for(color_hex), t_thick, cv2.LINE_AA)


def draw_boxes(rgb, xyxy, cls_ids, confs, names, colors,
               show_label=True, show_conf=True, focus=None):
    """Gambar bounding box berwarna per kelas. `focus` = indeks kendaraan yang disorot."""
    h, w = rgb.shape[:2]
    thick = max(2, round(max(h, w) / 400))
    scale = max(0.5, max(h, w) / 1400)
    t_thick = max(1, thick - 1)

    def label(i):
        return pretty(names[cls_ids[i]]) + (f" {confs[i]:.0%}" if show_conf else "")

    if focus is None:
        out = rgb.copy()
        for i, box in enumerate(xyxy):
            _box(out, box, colors[cls_ids[i]], label(i) if show_label else None,
                 thick, scale, t_thick)
        return out

    # mode sorot: gelapkan semua, terangkan hanya kendaraan terpilih
    out = (rgb * 0.4).astype(np.uint8)
    for i, box in enumerate(xyxy):
        if i != focus:
            _box(out, box, colors[cls_ids[i]], None, max(1, thick - 1), scale, t_thick)
    x1, y1, x2, y2 = (int(v) for v in xyxy[focus])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    out[y1:y2, x1:x2] = rgb[y1:y2, x1:x2]
    _box(out, xyxy[focus], colors[cls_ids[focus]], label(focus), thick + 1, scale, t_thick)
    return out


def to_png_bytes(rgb) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def stat_cards(total, per_class, names, colors):
    cards = ['<div class="stat total"><div class="ico">🚦</div>'
             f'<div class="n">{total}</div><div class="l">Total kendaraan</div></div>']
    for cid in sorted(names):
        n = per_class.get(cid, 0)
        zero = " zero" if n == 0 else ""
        cards.append(f'<div class="stat{zero}"><div class="ico" style="--c:{colors[cid]}">'
                     f'{ICON.get(names[cid], "🚘")}</div>'
                     f'<div class="n">{n}</div><div class="l">{pretty(names[cid])}</div></div>')
    md(f'<div class="stat-grid">{"".join(cards)}</div>')


def empty_state():
    md('<h2 class="sec">Cara kerja</h2>'
       '<div class="step-grid">'
       '<div class="step"><div class="no">1</div><b>Upload gambar</b>'
       '<span>Pilih foto lalu lintas atau kendaraan (JPG, PNG, WEBP), atau ambil foto dengan kamera.</span></div>'
       '<div class="step"><div class="no">2</div><b>Deteksi otomatis</b>'
       '<span>Model YOLOv8 menemukan dan mengklasifikasikan tiap kendaraan.</span></div>'
       '<div class="step"><div class="no">3</div><b>Lihat hasil</b>'
       '<span>Bandingkan gambar asli dan hasil, lihat jumlah per kelas, lalu klik baris tabel untuk menyorot satu kendaraan.</span></div>'
       '</div>')
    st.caption("Atur mode, confidence, IoU, dan ukuran inferensi di sidebar kiri.")


# ---- preset & state -------------------------------------------------
for _k, _v in dict(conf=0.25, iou=0.45, imgsz=_BALANCED_SIZE, cam_on=False).items():
    st.session_state.setdefault(_k, _v)


def apply_preset():
    p = PRESETS.get(st.session_state.get("preset"))
    if p:
        st.session_state.update(conf=p["conf"], iou=p["iou"], imgsz=p["imgsz"])


def reset_settings():
    st.session_state["preset"] = "Seimbang"
    apply_preset()


# =====================================================================
# MODEL
# =====================================================================
if not MODEL_PATH.exists():
    st.error(f"File model **{MODEL_PATH.name}** tidak ditemukan. "
             "Letakkan bobot hasil training (`best.pt`) di folder yang sama dengan `app.py`.")
    st.stop()

model = load_model(str(MODEL_PATH))
names = dict(model.names)
colors = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(sorted(names))}

# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    md('<div class="side-title">Pengaturan deteksi</div>')
    st.segmented_control("Mode", list(PRESETS), default="Seimbang", key="preset",
                         on_change=apply_preset)
    _p = PRESETS.get(st.session_state.get("preset"))
    st.caption(_p["note"] if _p else "Pengaturan kustom.")
    st.slider("Confidence threshold", 0.05, 0.95, step=0.05, key="conf",
              help="Deteksi dengan keyakinan di bawah nilai ini dibuang.")
    st.slider("IoU (NMS)", 0.1, 0.9, step=0.05, key="iou",
              help="Makin kecil, kotak yang saling tumpang-tindih makin agresif digabung.")
    st.select_slider("Ukuran inferensi (px)", options=SIZES, key="imgsz")
    st.markdown("**Tampilan**")
    show_label = st.toggle("Tampilkan label", value=True)
    show_conf = st.toggle("Tampilkan confidence", value=True)
    st.button("Kembalikan ke bawaan", on_click=reset_settings)
    st.divider()
    st.caption(f"Model: `{MODEL_PATH.name}`, {len(names)} kelas")
    st.caption("Kelas: " + ", ".join(pretty(names[i]) for i in sorted(names)))

# =====================================================================
# HEADER
# =====================================================================
md(f'<div class="nav"><div class="brand"><span class="logo"></span>{APP_TITLE}</div>'
   f'<div class="status"><i></i>Model siap, {len(names)} kelas</div></div>'
   '<div class="hero"><div>'
   '<h1>Deteksi kendaraan dari gambar, cepat dan jelas</h1>'
   f'<p class="lead">{APP_SUBTITLE}. Unggah foto, lalu lihat jenis dan jumlah tiap kendaraan.</p>'
   '<div class="badges"><span class="badge">YOLOv8</span>'
   f'<span class="badge">{len(names)} jenis kendaraan</span>'
   '<span class="badge">Computer Vision</span></div>'
   '<a class="cta" href="#mulai">Mulai deteksi</a></div>'
   f'<div class="hero-art">{HERO_SVG}</div></div>')

tab_detect, tab_perf, tab_about = st.tabs(["Deteksi", "Performa model", "Tentang"])

# =====================================================================
# TAB 1 - DETEKSI
# =====================================================================
with tab_detect:
    md('<div id="mulai"></div>')
    with st.container(key="booking"):
        c_text, c_in = st.columns([1, 1.2], gap="large")
        with c_text:
            md('<h2>Mulai deteksi</h2>'
               '<p class="lead">Unggah foto lalu lintas atau ambil foto langsung. '
               'Setiap kendaraan ditandai lengkap dengan kelas dan tingkat keyakinan.</p>'
               '<div class="chips"><span class="chip">JPG, PNG, WEBP</span>'
               '<span class="chip">Gambar besar otomatis dikecilkan</span></div>')
        with c_in:
            up = st.file_uploader("Upload gambar kendaraan", type=["jpg", "jpeg", "png", "webp"],
                                  label_visibility="collapsed")
            cam = None
            if st.session_state.cam_on:
                cam = st.camera_input("Ambil foto kendaraan", label_visibility="collapsed")
                st.button("Tutup kamera", key="cam_close",
                          on_click=lambda: st.session_state.update(cam_on=False))
            else:
                st.button("Atau ambil foto dengan kamera", key="cam_open",
                          on_click=lambda: st.session_state.update(cam_on=True))
    file = cam or up

    if file is None:
        empty_state()
    else:
        with st.spinner("Mendeteksi kendaraan..."):
            rgb, xyxy_all, cls_all, conf_all, ms = run_detection(
                file.getvalue(), float(st.session_state.conf),
                float(st.session_state.iou), int(st.session_state.imgsz))
        img_h, img_w = rgb.shape[:2]

        md('<h2 class="sec">Hasil deteksi</h2>'
           '<p class="sec-sub">Pilih kelas yang ingin ditampilkan dan atur cara melihat gambar.</p>')
        f_col, v_col = st.columns([1.7, 1], gap="large")
        with f_col:
            selected = st.pills("Filter kelas", options=sorted(names), selection_mode="multi",
                                default=sorted(names), key="cls_filter",
                                format_func=lambda i: pretty(names[i]))
        with v_col:
            view = st.segmented_control("Tampilan gambar",
                                        ["Berdampingan", "Hasil deteksi", "Gambar asli"],
                                        default="Berdampingan", key="view") or "Berdampingan"

        if not selected:
            st.warning("Pilih minimal satu kelas pada filter di atas.")
        else:
            mask = np.isin(cls_all, selected)
            xyxy = xyxy_all[mask]
            cls_ids = cls_all[mask].tolist()
            confs = conf_all[mask].tolist()

            # baris tabel yang diklik -> kendaraan yang disorot di gambar
            try:
                sel_rows = list(st.session_state["det_table"]["selection"]["rows"])
            except Exception:
                sel_rows = []
            focus = sel_rows[0] if sel_rows and sel_rows[0] < len(cls_ids) else None

            annotated = draw_boxes(rgb, xyxy, cls_ids, confs, names, colors,
                                   show_label, show_conf, focus)

            if view == "Berdampingan":
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Gambar asli**")
                    st.image(rgb, width="stretch")
                with c2:
                    st.markdown("**Hasil deteksi**")
                    st.image(annotated, width="stretch")
            elif view == "Hasil deteksi":
                st.image(annotated, width="stretch")
            else:
                st.image(rgb, width="stretch")

            md('<h2 class="sec">Informasi hasil</h2>')
            per_class = Counter(cls_ids)
            stat_cards(len(cls_ids), per_class, names, colors)

            if not cls_ids:
                st.warning("Tidak ada kendaraan terdeteksi. Coba turunkan *confidence threshold* "
                           "atau pilih mode Teliti di sidebar.")
            else:
                left, right = st.columns([1, 1.4], gap="large")
                with left:
                    st.markdown("**Jumlah per kelas**")
                    order = sorted(per_class)
                    df_c = pd.DataFrame({"Kelas": [pretty(names[c]) for c in order],
                                         "Jumlah": [per_class[c] for c in order]})
                    scale = alt.Scale(domain=list(df_c["Kelas"]), range=[colors[c] for c in order])
                    base = alt.Chart(df_c).encode(
                        y=alt.Y("Kelas:N", title=None,
                                sort=alt.EncodingSortField("Jumlah", order="descending")))
                    bars = base.mark_bar(cornerRadiusEnd=8, size=26).encode(
                        x=alt.X("Jumlah:Q", title=None, axis=alt.Axis(tickMinStep=1, grid=False)),
                        color=alt.Color("Kelas:N", scale=scale, legend=None),
                        tooltip=["Kelas", "Jumlah"])
                    labels = base.mark_text(align="left", dx=6, font="Poppins", fontSize=13,
                                            fontWeight=600, color="#141414").encode(
                        x="Jumlah:Q", text="Jumlah:Q")
                    chart = ((bars + labels)
                             .properties(height=max(120, 44 * len(df_c)), padding={"right": 28})
                             .configure_axis(labelFont="Poppins", labelFontSize=12,
                                             labelColor="#141414", domainColor="#BDBDBD",
                                             tickColor="#BDBDBD")
                             .configure_view(strokeWidth=0)
                             .configure(background="transparent"))
                    st.altair_chart(chart, theme=None)
                with right:
                    st.markdown("**Detail setiap deteksi**")
                    df_d = pd.DataFrame({
                        "No": range(1, len(cls_ids) + 1),
                        "Kelas": [pretty(names[c]) for c in cls_ids],
                        "Confidence (%)": [round(p * 100, 1) for p in confs],
                        "Lebar (px)": [int(r[2] - r[0]) for r in xyxy],
                        "Tinggi (px)": [int(r[3] - r[1]) for r in xyxy],
                    })
                    st.dataframe(df_d, hide_index=True, key="det_table", on_select="rerun",
                                 selection_mode="single-row", width="stretch",
                                 column_config={"Confidence (%)": st.column_config.ProgressColumn(
                                     "Confidence (%)", min_value=0, max_value=100, format="%.1f")})
                    st.caption("Klik satu baris untuk menyorot kendaraan itu pada gambar. "
                               "Klik lagi untuk membatalkan.")

                d1, d2, _ = st.columns([1, 1, 1.4])
                d1.download_button("Unduh gambar (PNG)", to_png_bytes(annotated),
                                   file_name="hasil_deteksi.png", mime="image/png", width="stretch")
                d2.download_button("Unduh data (CSV)", df_d.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_deteksi.csv", mime="text/csv", width="stretch")

            md('<div class="chips">'
               f'<span class="chip">Waktu inferensi {ms:.0f} ms</span>'
               f'<span class="chip">Gambar {img_w}×{img_h} px</span>'
               f'<span class="chip">Confidence ≥ {st.session_state.conf:.2f}</span>'
               f'<span class="chip">IoU {st.session_state.iou:.2f}</span>'
               f'<span class="chip">Ukuran inferensi {st.session_state.imgsz} px</span></div>')

# =====================================================================
# TAB 2 - PERFORMA MODEL
# =====================================================================
with tab_perf:
    md('<h2 class="sec">Evaluasi model</h2>')
    found = False
    for fname, title in [("perbandingan_model.csv", "Perbandingan konfigurasi model"),
                         ("metrik_per_kelas.csv", "Metrik per kelas (data uji)")]:
        p = APP_DIR / fname
        if p.exists():
            found = True
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(p), hide_index=True, width="stretch")

    imgs = [(f, c) for f, c in [("confusion_matrix_normalized.png", "Confusion matrix"),
                                ("PR_curve.png", "Kurva Precision-Recall"),
                                ("results.png", "Kurva training")]
            if (APP_DIR / "assets" / f).exists()]
    if imgs:
        found = True
        cols = st.columns(len(imgs))
        for col, (f, cap) in zip(cols, imgs):
            col.image(str(APP_DIR / "assets" / f), caption=cap, width="stretch")

    if not found:
        st.info("Belum ada file evaluasi. Salin `perbandingan_model.csv` dan `metrik_per_kelas.csv` "
                "(dari Google Drive hasil training) ke folder aplikasi, dan gambar `confusion_matrix_normalized.png`, "
                "`PR_curve.png`, `results.png` ke folder `assets/`, lalu muat ulang halaman.")

# =====================================================================
# TAB 3 - TENTANG
# =====================================================================
with tab_about:
    kelas = ", ".join(pretty(names[i]) for i in sorted(names))
    md('<h2 class="sec">Tentang aplikasi</h2><div class="info-grid">'
       '<div class="info"><h4>Tujuan</h4><p>Mendeteksi dan mengklasifikasikan kendaraan pada gambar, '
       'lengkap dengan jumlah per kelas dan tingkat keyakinan model.</p></div>'
       f'<div class="info"><h4>Model</h4><p>{MODEL_NAME}. Pipeline: transfer learning dari bobot COCO, '
       'fine-tuning pada dataset kendaraan, lalu evaluasi pada data uji.</p></div>'
       f'<div class="info"><h4>Dataset</h4><p>{DATASET_NAME}. {DATASET_NOTE} '
       f'<a href="{DATASET_SOURCE}" target="_blank" rel="noopener">Lihat sumber</a></p></div>'
       f'<div class="info"><h4>Kelas</h4><p>{kelas}.</p></div>'
       '</div>'
       '<h2 class="sec">Tips hasil terbaik</h2>'
       '<div class="info"><ul>'
       '<li>Gunakan gambar yang cukup terang dan kendaraan tidak terlalu kecil.</li>'
       '<li>Jika ada kendaraan yang terlewat, turunkan confidence threshold; jika banyak salah deteksi, naikkan.</li>'
       '<li>Kendaraan kecil atau jauh terbantu ukuran inferensi lebih besar (800-960 px) atau mode Teliti, '
       'dengan konsekuensi lebih lambat.</li>'
       '</ul></div>')

# =====================================================================
# FOOTER
# =====================================================================
md(f'<div class="footer"><div class="brand"><span class="logo"></span>{APP_TITLE}</div>'
   f'<p>{MODEL_NAME}. Dataset: {DATASET_NAME}.</p></div>')
