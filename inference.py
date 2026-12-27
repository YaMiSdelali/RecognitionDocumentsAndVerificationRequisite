# inference.py
import os
import re
import time
import logging
import tempfile
import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from peft import PeftModel


MODEL_VERSION = "1.0.0"

os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("ocr")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler("logs/requests.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(fh)


def log_request(filename: str, pages: int, confidence: float, dt: float):
    logger.info(
        f"file={filename} | pages={pages} | conf={confidence:.3f} | "
        f"time={dt:.2f}s | model_version={MODEL_VERSION}"
    )


RAW_CHARS = (
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    'abcdefghijklmnopqrstuvwxyz'
    '0123456789'
    'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ'
    'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
    ' .,:;!?()-/\\%№@ & += < >~`"\'_|'
)
CHARS = ''.join(dict.fromkeys(RAW_CHARS))
idx_to_char = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1


def decode_prediction(indices):
    text, prev = [], -1
    for idx in indices:
        if idx != prev and idx != 0:
            text.append(idx_to_char.get(idx, ''))
        prev = idx
    return ''.join(text)


def preprocess_for_crnn(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert('L'))
    _, th = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return th


def dedup_boxes(boxes, iou_thresh=0.5):
    keep = []
    for b in boxes:
        x1, y1, w1, h1 = b
        dup = False
        for k in keep:
            x2, y2, w2, h2 = k
            ix1, iy1 = max(x1, x2), max(y1, y2)
            ix2, iy2 = min(x1+w1, x2+w2), min(y1+h1, y2+h2)
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            union = w1*h1 + w2*h2 - inter
            if union > 0 and inter/union > iou_thresh:
                dup = True
                break
        if not dup:
            keep.append(b)
    return keep


def get_smart_line_boxes(binary_img: np.ndarray) -> list:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
    dilated = cv2.dilate(binary_img, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 8 and h > 6:
            boxes.append([x, y, w, h])
    boxes.sort(key=lambda b: (b[1], b[0]))
    final_boxes = []
    for (x, y, w, h) in boxes:
        if h > 80:
            roi = binary_img[y:y+h, x:x+w]
            hist = np.sum(roi, axis=1)
            in_line, start_y = False, 0
            for i, val in enumerate(hist):
                if val > 2 and not in_line:
                    in_line, start_y = True, i
                elif val <= 2 and in_line:
                    in_line = False
                    if i - start_y > 10:
                        final_boxes.append((x, y + start_y, w, i - start_y))
            if in_line:
                final_boxes.append((x, y + start_y, w, len(hist) - start_y))
        else:
            final_boxes.append((x, y, w, h))
    return dedup_boxes(final_boxes)


def dedup_lines(lines):
    unique, seen = [], set()
    for line in lines:
        key = line.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(line)
    return unique


# ============================================================
# 3. ВЕРИФИКАЦИЯ РЕКВИЗИТОВ
# ============================================================
CYR_TO_LAT = str.maketrans({
    'А':'A','В':'B','Е':'E','К':'K','М':'M','Н':'H','О':'O','Р':'P','С':'C','Т':'T','У':'Y','Х':'X',
    'а':'a','в':'b','е':'e','к':'k','м':'m','н':'h','о':'o','р':'p','с':'c','т':'t','у':'y','х':'x'
})

def normalize_text(t):
    if not t: return " "
    return t.replace('\u00A0', ' ').replace('\u2013','-').replace('\u2014','-')

def canon_digits(s):
    if s is None: return None
    s = str(s).strip().translate(str.maketrans({'O':'0','o':'0','О':'0','о':'0','l':'1','I':'1','|':'1','З':'3','з':'3','Б':'6','б':'6'}))
    digits = re.sub(r'\D', '', s)
    return digits if digits else None

def canon_number(s):
    if s is None: return None
    return str(s).strip().replace(' ', '').translate(CYR_TO_LAT).upper()

def validate_inn(inn):
    if inn is None: return False
    if len(inn) == 10:
        return sum(int(inn[i]) * [2,4,10,3,5,9,4,6,8][i] for i in range(9)) % 11 % 10 == int(inn[9])
    if len(inn) == 12:
        s10 = sum(int(inn[i]) * [7,2,4,10,3,5,9,4,6,8][i] for i in range(10)) % 11 % 10
        s11 = sum(int(inn[i]) * [3,7,2,4,10,3,5,9,4,6,8][i] for i in range(11)) % 11 % 10
        return s10 == int(inn[10]) and s11 == int(inn[11])
    return False

def validate_kpp(kpp): return kpp is not None and len(kpp) == 9 and kpp.isdigit()

def validate_ogrn(ogrn):
    if ogrn is None: return False
    if len(ogrn) == 13: return int(ogrn[:12]) % 11 % 10 == int(ogrn[12])
    if len(ogrn) == 15: return int(ogrn[:14]) % 13 % 10 == int(ogrn[14])
    return False

def validate_bik(bik):
    if bik is None: return False
    if len(bik) != 9 or not bik.isdigit(): return False
    return bik.startswith('04')

INN_RE = re.compile(r'(?:ИНН|INN|ИHН|UHН|ИНH|ИНN|1НН)\s*[:№\-\.]?\s*(\d{10}|\d{12})', re.IGNORECASE)
KPP_RE = re.compile(r'(?:КПП|KPP|КПH|KПП|KПH)\s*[:№\-\.]?\s*(\d{9})', re.IGNORECASE)
OGRN_RE = re.compile(r'(?:ОГРН|OGRN|ОГРH|OГРН|0ГРН|ОГРНИП)\s*[:№\-\.]?\s*(\d{13}|\d{15})', re.IGNORECASE)
BIK_RE = re.compile(r'(?:БИК|BIK|BИK|БИK)\s*[:№\-\.]?\s*(\d{9})', re.IGNORECASE)
NUMBER_RE = re.compile(r'(?:№|номер|N)\s*[:\-]?\s*([A-Za-zА-Яа-я0-9][A-Za-zА-Яа-я0-9\-/\.]{1,20})', re.IGNORECASE)

HOMOGLYPHS = str.maketrans({
    'A':'А','B':'В','E':'Е','K':'К','M':'М','H':'Н','O':'О','P':'Р','C':'С','T':'Т','Y':'У','X':'Х',
    'a':'а','b':'в','e':'е','k':'к','m':'м','h':'н','o':'о','p':'р','c':'с','t':'т','y':'у','x':'х',
    '0':'О','1':'І','3':'З','6':'Б',
})

def _norm_kw(s): return s.upper().translate(HOMOGLYPHS)

def _char_error_rate(pred, gt):
    if not pred or not gt: return 1.0
    m, n = len(pred), len(gt)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            cost = 0 if pred[i-1] == gt[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[m][n] / n

def _is_like(word, target, max_dist=1):
    w = _norm_kw(re.sub(r'[^A-Za-zА-Яа-я]', '', word))
    t = _norm_kw(target)
    if not w: return False
    return _char_error_rate(w, t) <= max_dist

def _digits_in_window(window, lengths, validator):
    for m in re.findall(r'(?:\d[\s\-]?){%d,}' % min(lengths), window):
        d = canon_digits(m)
        if d and len(d) in lengths and validator(d):
            return d
    return None


def extract_requisites_aggressive(text):
    """Извлечение реквизитов с разделением заказчик/исполнитель."""
    if not text:
        return {k: None for k in ['inn','kpp','ogrn','bik','number',
                                  'inn_customer','inn_executor',
                                  'kpp_customer','kpp_executor',
                                  'ogrn_customer','ogrn_executor']}
    text = normalize_text(text)
    req = {
        'inn': None, 'kpp': None, 'ogrn': None, 'bik': None, 'number': None,
        'inn_customer': None, 'inn_executor': None,
        'kpp_customer': None, 'kpp_executor': None,
        'ogrn_customer': None, 'ogrn_executor': None,
    }

    customer_matches = list(re.finditer(r'(?:Заказчик|Customer|ЗАКАЗЧИК)', text, re.IGNORECASE))
    executor_matches = list(re.finditer(r'(?:Исполнитель|Исполнител|Executor|ИСПОЛНИТЕЛЬ)', text, re.IGNORECASE))

    def find_requisites_near(position, prefix):
        start = max(0, position - 50)
        end = min(len(text), position + 300)
        ctx = text[start:end]
        for m in INN_RE.finditer(ctx):
            cand = canon_digits(m.group(1))
            if cand and validate_inn(cand):
                req[f'{prefix}inn'] = cand
                if req['inn'] is None: req['inn'] = cand
                break
        for m in KPP_RE.finditer(ctx):
            cand = canon_digits(m.group(1))
            if cand and validate_kpp(cand):
                req[f'{prefix}kpp'] = cand
                if req['kpp'] is None: req['kpp'] = cand
                break
        for m in OGRN_RE.finditer(ctx):
            cand = canon_digits(m.group(1))
            if cand and validate_ogrn(cand):
                req[f'{prefix}ogrn'] = cand
                if req['ogrn'] is None: req['ogrn'] = cand
                break

    if customer_matches:
        find_requisites_near(customer_matches[0].start(), 'customer_')
    if executor_matches:
        find_requisites_near(executor_matches[0].start(), 'executor_')

    # Глобальный fallback
    if req['inn'] is None:
        for m in INN_RE.finditer(text):
            cand = canon_digits(m.group(1))
            if cand and validate_inn(cand): req['inn'] = cand; break
    if req['kpp'] is None:
        for m in KPP_RE.finditer(text):
            cand = canon_digits(m.group(1))
            if cand and validate_kpp(cand): req['kpp'] = cand; break
    if req['ogrn'] is None:
        for m in OGRN_RE.finditer(text):
            cand = canon_digits(m.group(1))
            if cand and validate_ogrn(cand): req['ogrn'] = cand; break

    for m in BIK_RE.finditer(text):
        cand = canon_digits(m.group(1))
        if cand and validate_bik(cand): req['bik'] = cand; break

    number = None
    for m in NUMBER_RE.finditer(text):
        cand = canon_number(m.group(1))
        if cand and len(cand) >= 2 and any(c.isdigit() for c in cand):
            number = cand; break
    req['number'] = number
    return req


# ============================================================
# 4. КОНВЕРТАЦИЯ ДОКУМЕНТОВ
# ============================================================
def document_to_images(file_path: str, max_pages: int = 5, dpi: int = 200) -> list:
    ext = os.path.splitext(file_path)[1].lower()
    images = []
    if ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
        images.append(Image.open(file_path).convert('RGB'))
    elif ext == '.pdf':
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(file_path)
            for i in range(min(len(pdf), max_pages)):
                images.append(pdf[i].render(scale=dpi/72).to_pil().convert('RGB'))
        except ImportError:
            from pdf2image import convert_from_path
            images = convert_from_path(file_path, dpi=dpi, first_page=1, last_page=max_pages)
    elif ext == '.docx':
        from docx2pdf import convert
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_pdf = tmp.name
        try:
            convert(file_path, tmp_pdf)
            images = document_to_images(tmp_pdf, max_pages, dpi)
        finally:
            try: os.unlink(tmp_pdf)
            except OSError: pass
    else:
        raise ValueError(f"Неподдерживаемый формат: {ext}")
    return images


# ============================================================
# 5. КАСКАДНЫЙ ДВИЖОК
# ============================================================
class HybridOCR:
    def __init__(self,
                 crnn_onnx='models/crnn.onnx',
                 trocr_model='raxtemur/trocr-base-ru',
                 lora='./my_trocr_lora',
                 conf_threshold=0.90):
        self.crnn = ort.InferenceSession(crnn_onnx, providers=["CPUExecutionProvider"])
        self.crnn_input_name = self.crnn.get_inputs()[0].name
        self.trocr_proc = TrOCRProcessor.from_pretrained(trocr_model)
        base = VisionEncoderDecoderModel.from_pretrained(trocr_model)
        self.trocr = PeftModel.from_pretrained(base, lora)
        self.trocr.eval()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.trocr.to(self.device)
        self.conf_threshold = conf_threshold
        self.version = MODEL_VERSION

    def _recognize_line_crnn(self, line_img: Image.Image):
        img_gray = line_img.convert('L')
        aspect = img_gray.width / img_gray.height
        new_width = min(max(int(32 * aspect), 32), 512)
        resized = img_gray.resize((new_width, 32), Image.BILINEAR)
        arr = np.array(resized, dtype=np.float32) / 255.0
        x = arr[np.newaxis, np.newaxis, :, :]
        output, input_lengths = self.crnn.run(None, {self.crnn_input_name: x})
        exp = np.exp(output - output.max(axis=2, keepdims=True))
        probs = exp / exp.sum(axis=2, keepdims=True)
        preds = probs.argmax(axis=2)
        length = int(input_lengths[0]) if np.ndim(input_lengths) == 1 else int(input_lengths[0][0])
        text, confs, prev = [], [], -1
        for t in range(length):
            idx = int(preds[0, t])
            if idx != prev and idx != 0:
                text.append(idx_to_char.get(idx, ''))
                confs.append(float(probs[0, t, idx]))
            prev = idx
        return ''.join(text), (float(np.mean(confs)) if confs else 0.0)

    def _recognize_line_trocr(self, pil_img: Image.Image):
        if pil_img.width < 10 or pil_img.height < 10:
            return " "
        pv = self.trocr_proc(images=pil_img.convert("RGB"), return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            ids = self.trocr.generate(pv, max_length=64, num_beams=1,
                                      eos_token_id=self.trocr_proc.tokenizer.sep_token_id)
        text = self.trocr_proc.batch_decode(ids, skip_special_tokens=True)[0]
        text = re.sub(r'[0ОoО]ГРН', 'ОГРН', text, flags=re.IGNORECASE)
        text = re.sub(r'[6бББ]ИК', 'БИК', text, flags=re.IGNORECASE)
        text = re.sub(r'[иИ][нН][нН]', 'ИНН', text)
        text = re.sub(r'[кК][пП][пП]', 'КПП', text)
        if sum(c.isdigit() for c in text) > 3:
            text = text.translate(str.maketrans({'O':'0','o':'0','О':'0','о':'0','З':'3','з':'3','Б':'6','б':'6','I':'1','l':'1','|':'1'}))
        return text

    def process_page(self, img: Image.Image, enable_trocr: bool = True) -> dict:
        binary = preprocess_for_crnn(img)
        boxes = get_smart_line_boxes(binary)
        lines_text, confidences = [], []
        for (x, y, w, h) in boxes:
            crop_box = (max(0, x-10), max(0, y-5), min(img.width, x+w+20), min(img.height, y+h+5))
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                continue
            crop = img.crop(crop_box)
            if crop.width < 5 or crop.height < 5:
                continue
            text, conf = self._recognize_line_crnn(crop)
            if enable_trocr:
                req = extract_requisites_aggressive(text)
                has_valid = any(v is not None for v in req.values())
                has_kw = any(kw in text.upper() for kw in ["ИНН","КПП","ОГРН","БИК"])
                if (not has_valid) and (has_kw or conf < self.conf_threshold):
                    try:
                        trocr_text = self._recognize_line_trocr(crop)
                        if trocr_text.strip():
                            text = trocr_text; conf = 1.0
                    except Exception:
                        pass
            if text.strip():
                lines_text.append(text); confidences.append(conf)
        full_text = "\n".join(dedup_lines(lines_text))
        if enable_trocr:
            req_full = extract_requisites_aggressive(full_text)
            missing = [f for f in ['inn','kpp','ogrn','bik'] if req_full.get(f) is None]
            if missing:
                try:
                    w, h = img.size
                    bottom = img.crop((0, int(h*0.55), w, h))
                    if bottom.width > 1500:
                        bottom = bottom.resize((1500, int(bottom.height*1500/bottom.width)))
                    trocr_full = self._recognize_line_trocr(bottom)
                    if trocr_full.strip():
                        full_text += "\n" + trocr_full
                except Exception:
                    pass
        return {
            'text': full_text,
            'requisites': extract_requisites_aggressive(full_text),
            'confidence': float(np.mean(confidences)) if confidences else 0.0,
            'model_used': 'CRNN+TrOCR' if enable_trocr else 'CRNN',
        }

    def process_document(self, file_path: str, enable_trocr: bool = True) -> dict:
        images = document_to_images(file_path)
        all_text, all_req = [], {
            'inn': None, 'kpp': None, 'ogrn': None, 'bik': None, 'number': None,
            'inn_customer': None, 'inn_executor': None,
            'kpp_customer': None, 'kpp_executor': None,
            'ogrn_customer': None, 'ogrn_executor': None,
        }
        confs = []
        t0 = time.time()
        for i, img in enumerate(images):
            result = self.process_page(img, enable_trocr=enable_trocr)
            all_text.append(f"--- Страница {i+1} ---\n{result['text']}")
            confs.append(result['confidence'])
            for k, v in result['requisites'].items():
                if all_req[k] is None and v is not None:
                    all_req[k] = v
        dt = time.time() - t0
        avg_conf = float(np.mean(confs)) if confs else 0.0
        log_request(os.path.basename(file_path), len(images), avg_conf, dt)
        return {
            'text': "\n\n".join(all_text),
            'requisites': all_req,
            'pages': len(images),
            'confidence': avg_conf,
            'model_used': 'CRNN+TrOCR' if enable_trocr else 'CRNN',
            'inference_time_s': round(dt, 2),
        }

    def health(self) -> dict:
        crnn_ok = os.path.exists("models/crnn.onnx")
        lora_ok = os.path.exists("./my_trocr_lora")
        return {
            "status": "ok" if (crnn_ok and lora_ok) else "degraded",
            "model_version": MODEL_VERSION,
            "crnn_onnx": crnn_ok,
            "trocr_lora": lora_ok,
            "device": str(self.device),
        }

    def benchmark(self, img: Image.Image, n: int = 10) -> dict:
        times = []
        for _ in range(n):
            t = time.perf_counter()
            self.process_page(img)
            times.append((time.perf_counter() - t) * 1000)
        arr = np.array(times)
        return {
            "runs": n,
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }


# ============================================================
# 6. ГЛОБАЛЬНЫЙ КЭШ
# ============================================================
_engine = None

def get_engine():
    global _engine
    if _engine is None:
        _engine = HybridOCR()
    return _engine