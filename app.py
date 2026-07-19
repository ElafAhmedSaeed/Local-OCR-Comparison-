# streamlit run app.py

import html
import json
import os
import time
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np
import streamlit as st
import torch
from PIL import Image

# Reduce Surya batch sizes before importing/loading its models.
# This is safer for GPUs with limited VRAM.
os.environ.setdefault("RECOGNITION_BATCH_SIZE", "8")
os.environ.setdefault("DETECTOR_BATCH_SIZE", "2")
os.environ.setdefault("TORCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="OCR Comparison",
    page_icon="🔎",
    layout="wide",
)

def ltr(text: str) -> str:
    """
    عزل النص الإنجليزي داخل الجملة العربية.
    LRI  = Left-to-Right Isolate
    PDI  = Pop Directional Isolate
    """
    return f"\u2066{text}\u2069"


def format_ocr_text_for_html(text: str) -> str:
    """
    تجهيز نتيجة OCR للعرض الآمن، مع تحديد اتجاه كل سطر بصورة مستقلة.
    """
    formatted_lines: list[str] = []

    for line in text.splitlines():
        safe_line = html.escape(line)

        if safe_line.strip():
            formatted_lines.append(
                f'<div class="ocr-line" dir="auto">{safe_line}</div>'
            )
        else:
            formatted_lines.append(
                '<div class="ocr-line empty-line">&nbsp;</div>'
            )

    return "\n".join(formatted_lines)

st.markdown(
    """
    <style>
        html,
        body,
        [class*="css"] {
            font-family: Tahoma, Arial, sans-serif;
        }

        .main-title {
            direction: rtl;
            text-align: center;
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }

        .sub-title {
            direction: ltr;
            text-align: center;
            color: #666;
            margin-bottom: 1.4rem;
            unicode-bidi: isolate;
        }

        .section-title,
        .result-title {
            direction: rtl;
            text-align: right;
            font-size: 1.65rem;
            font-weight: 750;
            margin-top: 0.5rem;
            margin-bottom: 0.8rem;
        }

        .result-box {
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            overflow-y: auto;
            min-height: 430px;
            max-height: 620px;
            padding: 1rem;
            border: 1px solid #d7d7d7;
            border-radius: 10px;
            background: rgba(128, 128, 128, 0.06);
            font-family: Tahoma, Arial, sans-serif;
            line-height: 1.9;
        }

        .ocr-line {
            unicode-bidi: plaintext;
            white-space: pre-wrap;
            margin-bottom: 0.2rem;
        }

        .ocr-line[dir="rtl"] {
            direction: rtl;
            text-align: right;
        }

        .ocr-line[dir="ltr"] {
            direction: ltr;
            text-align: left;
        }

        .empty-line {
            min-height: 0.8rem;
        }

        div[data-testid="stButton"] > button {
            width: 100%;
            min-height: 3rem;
            font-weight: 700;
            unicode-bidi: plaintext;
        }

        div[data-testid="stFileUploader"] label,
        div[data-testid="stTextInput"] label {
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
            width: 100%;
        }

        div[data-testid="stAlert"],
        div[data-testid="stExpander"] summary,
        div[data-testid="stCaptionContainer"] {
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
        }

        div[data-testid="stMetric"] {
            direction: rtl;
            text-align: center;
        }

        div[data-testid="stMetricLabel"] {
            direction: rtl;
            justify-content: center;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_first_page(uploaded_file) -> Image.Image:
    """Read an uploaded image or render the first page of a PDF."""
    file_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".pdf":
        document = fitz.open(stream=file_bytes, filetype="pdf")
        if document.page_count == 0:
            raise ValueError("ملف PDF لا يحتوي على صفحات.")

        page = document.load_page(0)
        # 2x scale gives OCR engines a clearer image without becoming too large.
        matrix = fitz.Matrix(2.0, 2.0)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples,
        )
        document.close()
        return image

    return Image.open(uploaded_file).convert("RGB")


def find_tesseract_executable() -> str | None:
    """Find a common Windows Tesseract installation automatically."""
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def get_easyocr_reader():
    import easyocr
    import torch

    return easyocr.Reader(
        ["ar", "en"],
        gpu=torch.cuda.is_available(),
    )

@st.cache_resource(show_spinner=False)
def get_paddleocr_reader():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        lang="ar",
        ocr_version="PP-OCRv5",

        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,

        device="cpu",

        # حل خطأ oneDNN:
        enable_mkldnn=False,
    )


# @st.cache_resource(show_spinner=False)
# def get_paddleocr_reader():
#     import paddle
#     from paddleocr import PaddleOCR
#
#     device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
#
#     # Arabic is provided through the PP-OCRv5 multilingual model family.
#     return PaddleOCR(
#         lang="ar",
#         ocr_version="PP-OCRv5",
#         use_doc_orientation_classify=False,
#         use_doc_unwarping=False,
#         use_textline_orientation=False,
#         device=device,
#     )


@st.cache_resource(show_spinner=False)
def get_surya_readers():
    # This code targets surya-ocr==0.17.1.
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor

    foundation = FoundationPredictor()
    recognition = RecognitionPredictor(foundation)
    detection = DetectionPredictor()
    return recognition, detection


def normalize_text(lines: list[str]) -> str:
    clean_lines = [str(line).strip() for line in lines if str(line).strip()]
    return "\n".join(clean_lines)


def run_tesseract(image: Image.Image, custom_path: str = "") -> tuple[str, dict[str, Any]]:
    import pytesseract

    executable = custom_path.strip() or find_tesseract_executable()
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable

    installed_languages = pytesseract.get_languages(config="")
    language = "ara+eng" if "ara" in installed_languages else "eng"

    text = pytesseract.image_to_string(
        image,
        lang=language,
        config="--oem 3 --psm 6",
    )

    metadata = {
        "Device": "CPU",
        "Language model": language,
        "Lines": len([x for x in text.splitlines() if x.strip()]),
        "Characters": len(text.strip()),
    }
    return text.strip(), metadata


def run_easyocr(image: Image.Image) -> tuple[str, dict[str, Any]]:
    reader = get_easyocr_reader()
    results = reader.readtext(np.array(image), detail=1, paragraph=False)

    # Sort primarily by vertical position. For items on the same line,
    # use right-to-left order, which is more suitable for Arabic.
    def sort_key(item):
        box = item[0]
        top_y = min(point[1] for point in box)
        right_x = max(point[0] for point in box)
        return round(top_y / 15), -right_x

    ordered = sorted(results, key=sort_key)
    text = normalize_text([item[1] for item in ordered])
    confidences = [float(item[2]) for item in ordered if len(item) > 2]

    metadata = {
        "Device": "GPU" if torch.cuda.is_available() else "CPU",
        "Detected blocks": len(ordered),
        "Average confidence": (
            round(sum(confidences) / len(confidences), 4)
            if confidences
            else None
        ),
        "Characters": len(text),
    }
    return text, metadata


def _to_plain_dict(value: Any) -> dict[str, Any]:
    """Convert Paddle/Surya result objects to a normal dictionary."""
    if value is None:
        return {}

    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}

    if hasattr(value, "dict"):
        dumped = value.dict()
        return dumped if isinstance(dumped, dict) else {}

    return {}


def run_paddleocr(image: Image.Image) -> tuple[str, dict[str, Any]]:
    reader = get_paddleocr_reader()
    predictions = list(reader.predict(np.array(image)))

    all_texts: list[str] = []
    all_scores: list[float] = []

    for prediction in predictions:
        raw_json = getattr(prediction, "json", {})
        if callable(raw_json):
            raw_json = raw_json()

        data = _to_plain_dict(raw_json)
        payload = data.get("res", data)

        texts = payload.get("rec_texts", []) or []
        scores = payload.get("rec_scores", []) or []

        all_texts.extend(str(text) for text in texts if str(text).strip())

        try:
            all_scores.extend(float(score) for score in list(scores))
        except TypeError:
            pass

    text = normalize_text(all_texts)
    metadata = {
        "Device": "CPU",
        "Detected blocks": len(all_texts),
        "Average confidence": (
            round(sum(all_scores) / len(all_scores), 4)
            if all_scores
            else None
        ),
        "Characters": len(text),
    }
    return text, metadata


def run_surya(image: Image.Image) -> tuple[str, dict[str, Any]]:
    recognition, detection = get_surya_readers()
    predictions = recognition([image], det_predictor=detection)

    if not predictions:
        return "", {
            "Device": "GPU" if torch.cuda.is_available() else "CPU",
            "Detected lines": 0,
            "Average confidence": None,
            "Characters": 0,
        }

    prediction = predictions[0]

    # Surya 0.17.1 normally exposes text_lines as objects.
    text_lines = getattr(prediction, "text_lines", None)

    if text_lines is None:
        prediction_dict = _to_plain_dict(prediction)
        text_lines = prediction_dict.get("text_lines", [])

    lines: list[str] = []
    confidences: list[float] = []

    for line in text_lines or []:
        if isinstance(line, dict):
            text = line.get("text", "")
            confidence = line.get("confidence")
        else:
            text = getattr(line, "text", "")
            confidence = getattr(line, "confidence", None)

        if str(text).strip():
            lines.append(str(text).strip())

        if confidence is not None:
            try:
                confidences.append(float(confidence))
            except (TypeError, ValueError):
                pass

    text = normalize_text(lines)
    metadata = {
        "Device": "GPU" if torch.cuda.is_available() else "CPU",
        "Detected lines": len(lines),
        "Average confidence": (
            round(sum(confidences) / len(confidences), 4)
            if confidences
            else None
        ),
        "Characters": len(text),
    }
    return text, metadata


def execute_engine(engine_name: str, image: Image.Image, tesseract_path: str):
    functions = {
        "Tesseract": lambda: run_tesseract(image, tesseract_path),
        "PaddleOCR": lambda: run_paddleocr(image),
        "EasyOCR": lambda: run_easyocr(image),
        "Surya OCR": lambda: run_surya(image),
    }

    started = time.perf_counter()
    text, metadata = functions[engine_name]()
    elapsed = time.perf_counter() - started

    metadata["Execution time (seconds)"] = round(elapsed, 3)
    metadata["Engine"] = engine_name
    return text, metadata


if "result_text" not in st.session_state:
    st.session_state.result_text = ""
if "result_meta" not in st.session_state:
    st.session_state.result_meta = {}
if "selected_engine" not in st.session_state:
    st.session_state.selected_engine = ""

st.markdown(
    """
    <div class="main-title" dir="rtl">
        مقارنة محركات <bdi dir="ltr">OCR</bdi>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sub-title" dir="ltr">
        Tesseract • PaddleOCR • EasyOCR • Surya OCR
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    f"ارفع صورة أو ملف {ltr('PDF')}",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "pdf"],
)

with st.expander(
    f"إعداد {ltr('Tesseract')} على {ltr('Windows')}",
    expanded=False,
):
    tesseract_path = st.text_input(
        (
            f"مسار {ltr('tesseract.exe')} — "
            f"اتركه فارغاً عند إضافته إلى {ltr('PATH')}"
        ),
        value="",
        placeholder=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )

left, right = st.columns([1.05, 1], gap="large")

with left:
    st.markdown(
        '<div class="section-title">المستند والأدوات</div>',
        unsafe_allow_html=True,
    )

    if uploaded_file is None:
        st.info(
            f"ارفع صورة أو ملف {ltr('PDF')} أولاً، ثم اختر محرك {ltr('OCR')}."
        )
        image = None
    else:
        try:
            image = load_first_page(uploaded_file)
            st.image(
                image,
                caption=(
                    "الصورة المستخدمة في المقارنة — "
                    f"الصفحة الأولى فقط عند رفع ملف {ltr('PDF')}"
                ),
                use_container_width=True,
            )
        except Exception as exc:
            image = None
            st.error(f"تعذر قراءة الملف: {exc}")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    buttons = [
        (col1, "Tesseract", f"تشغيل {ltr('Tesseract')}"),
        (col2, "PaddleOCR", f"تشغيل {ltr('PaddleOCR')}"),
        (col3, "EasyOCR", f"تشغيل {ltr('EasyOCR')}"),
        (col4, "Surya OCR", f"تشغيل {ltr('Surya OCR')}"),
    ]

    for column, engine, label in buttons:
        with column:
            clicked = st.button(
                label,
                key=f"button_{engine}",
                disabled=image is None,
            )

        if clicked and image is not None:
            try:
                with st.spinner(f"جارٍ تشغيل {ltr(engine)}..."):
                    result_text, result_meta = execute_engine(
                        engine,
                        image,
                        tesseract_path,
                    )
                st.session_state.result_text = result_text
                st.session_state.result_meta = result_meta
                st.session_state.selected_engine = engine
            except Exception as exc:
                st.session_state.result_text = ""
                st.session_state.result_meta = {
                    "Engine": engine,
                    "Error": str(exc),
                }
                st.session_state.selected_engine = engine

with right:
    if st.session_state.selected_engine:
        safe_engine_name = html.escape(st.session_state.selected_engine)
        st.markdown(
            f"""
            <div class="result-title" dir="rtl">
                النتيجة: <bdi dir="ltr">{safe_engine_name}</bdi>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="result-title" dir="rtl">لوحة النتيجة</div>',
            unsafe_allow_html=True,
        )

    metadata = st.session_state.result_meta
    if metadata:
        metric_columns = st.columns(3)
        metric_columns[0].metric(
            "الوقت",
            f"{metadata.get('Execution time (seconds)', '-')} s",
        )
        metric_columns[1].metric(
            "الحروف",
            metadata.get("Characters", "-"),
        )
        confidence = metadata.get("Average confidence", "-")
        metric_columns[2].metric(
            "متوسط الثقة",
            confidence if confidence is not None else "-",
        )

        device = metadata.get("Device")
        if device:
            st.caption(f"جهاز التنفيذ: {ltr(str(device))}")

    if metadata.get("Error"):
        st.error(metadata["Error"])
        st.markdown(
            """
            راجع تثبيت المحرك المطلوب. بقية المحركات ستظل قابلة للتشغيل بصورة مستقلة.
            """
        )
    elif st.session_state.result_text:
        formatted_text = format_ocr_text_for_html(
            st.session_state.result_text
        )
        st.markdown(
            f'<div class="result-box" dir="auto">{formatted_text}</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            f"تنزيل النتيجة {ltr('TXT')}",
            data=st.session_state.result_text.encode("utf-8"),
            file_name=f"{st.session_state.selected_engine}_result.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.markdown(
            '<div class="result-box">ستظهر نتيجة المحرك المختار هنا.</div>',
            unsafe_allow_html=True,
        )

    if metadata:
        with st.expander("تفاصيل التشغيل"):
            st.json(metadata)

st.caption(
    "للمقارنة الصحيحة استخدم الملف نفسه، ولا تغيّر دقة الصورة بين المحركات."
)