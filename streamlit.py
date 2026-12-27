# streamlit.py
"""
Streamlit frontend. Обращается к FastAPI backend по HTTP.
Требование методички п.3.6: frontend = Streamlit.
Запуск: streamlit run streamlit.py
"""
import os
import time
import requests
import streamlit as st
from PIL import Image

# Адрес FastAPI backend (берётся из переменной окружения или дефолт)
API_URL = os.environ.get("OCR_API_URL", "http://localhost:8000")

st.set_page_config(page_title="1С-КСУ: Проверка реквизитов", layout="centered")

st.title("Извлечение и верификация реквизитов")
st.write("Загрузите документ (PDF, DOCX, PNG, JPG) для распознавания и извлечения реквизитов.")


@st.cache_resource(ttl=60)
def check_health():
    """Проверка доступности backend."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"status": "unreachable", "error": str(e)}


# --- Health-панель в sidebar ---
health = check_health()
with st.sidebar:
    st.header("Состояние системы")
    if health.get("status") == "ok":
        st.success("✅ Backend доступен")
        st.write(f"**Версия модели:** {health.get('model_version', '?')}")
        st.write(f"**Устройство:** {health.get('device', '?')}")
        st.write(f"**CRNN ONNX:** {'✅' if health.get('crnn_onnx') else '❌'}")
        st.write(f"**TrOCR LoRA:** {'✅' if health.get('trocr_lora') else '❌'}")
    else:
        st.error(f"⚠️ Backend недоступен: {health.get('error', health.get('status'))}")
        st.info(f"API URL: {API_URL}")
        st.info("Запустите backend: `uvicorn src.api:app --port 8000`")

uploaded_file = st.file_uploader(
    "Выберите документ",
    type=["png", "jpg", "jpeg", "pdf", "docx"],
)

if uploaded_file is not None:
    st.info(f"Файл загружен: {uploaded_file.name} ({uploaded_file.type})")

    # Превью для изображений
    if uploaded_file.type.startswith("image/"):
        try:
            img = Image.open(uploaded_file)
            st.image(img, caption="Превью", use_container_width=True)
            uploaded_file.seek(0)  # сбрасываем курсор для повторного чтения
        except Exception:
            pass

    if st.button("Запустить обработку"):
        if health.get("status") != "ok":
            st.error("Backend недоступен. Запустите FastAPI-сервер.")
        else:
            with st.spinner("Отправка на backend и распознавание..."):
                t0 = time.time()
                try:
                    resp = requests.post(
                        f"{API_URL}/predict",
                        files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                        timeout=300,  # 5 минут на случай больших PDF
                    )
                    dt = time.time() - t0

                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(
                            f"✅ Обработка завершена за {data['inference_time_s']:.2f} сек "
                            f"({data['pages']} стр.)"
                        )
                        st.write(
                            f"**Модель:** {data['model_used']}  |  "
                            f"**Версия:** {data['model_version']}  |  "
                            f"**Уверенность:** {data['confidence']:.3f}"
                        )

                        st.subheader("Извлечённые реквизиты")
                        st.json(data["requisites"])

                        st.subheader("Распознанный текст (превью)")
                        st.text_area("Текст", data["text_preview"], height=300)
                    else:
                        st.error(f"Ошибка backend: {resp.status_code} — {resp.json().get('detail')}")
                except requests.ConnectionError:
                    st.error("Не удалось соединиться с backend. Запущен ли uvicorn?")
                except requests.Timeout:
                    st.error("Превышено время ожидания ответа от backend.")
                except Exception as e:
                    st.error(f"Неожиданная ошибка: {e}")
else:
    st.info("Документ ещё не загружен.")