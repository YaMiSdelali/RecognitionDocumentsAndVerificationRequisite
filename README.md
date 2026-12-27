# Извлечение и верификация реквизитов документов

Каскадная OCR-система **CRNN + TrOCR** для распознавания документов
(акты, ТЗ, договоры, карточки предприятия, сметы) и извлечения реквизитов
(ИНН, КПП, ОГРН, БИК, номер счёта) с верификацией контрольных сумм.

## Описание проекта

Сервис принимает на вход изображение или PDF документа, выполняет:
1. **Детекцию и распознавание текста** каскадом CRNN (строки) → TrOCR (символы, LoRA-адаптация на русский язык).
2. **Извлечение реквизитов** регулярными выражениями и эвристиками.
3. **Верификацию** контрольных сумм ИНН, КПП, ОГРН, БИК, номера счёта.

Результат возвращается пользователю через веб-интерфейс (Streamlit).

## Архитектура ИНС

- **CRNN** (Convolutional + BiLSTM + CTC) — распознавание строк текста на изображениях. Экспортирована в ONNX (`models/crnn.onnx`).
- **TrOCR** (Transformer-based OCR) с LoRA-адаптацией (`trocr_base_ru_best_lora.zip`) — уточнённое распознавание сложных полей. Экспортирован в ONNX (`models/trocr_encoder.onnx`).
- Обучение проводилось на кастомном датасете (`data/`), метрики — CER/WER (см. `crnn_metrics.json`).

![Графики обучения](training_curves.png)

## Перечень технологий внедрения

| Компонент | Технология |
|---|---|
| Язык | Python 3.10+ |
| ML-фреймворк | PyTorch, ONNX Runtime |
| OCR-модели | CRNN, TrOCR (LoRA) |
| Веб-интерфейс | Streamlit |
| Контейнеризация | Docker, Docker Compose |
| Мониторинг (бонус) | Prometheus, Grafana |
| Хранение артефактов | Docker Hub |

## Метрики Grafana (бонус-задача)

- `http_requests_total` — количество запросов к сервису (по статусам 2xx/4xx/5xx).
- `request_duration_seconds` — латентность инференса (p50/p95/p99).
- `model_inference_errors_total` — ошибки распознавания.
- `container_cpu_usage_seconds_total`, `container_memory_usage_bytes` — утилизация ресурсов.
- `verification_failures_total` — количество документов, не прошедших верификацию КС.

## Быстрый старт

### Через Docker Compose

1. Убедись, что установлены [Docker](https://docs.docker.com/get-docker/) и [Docker Compose](https://docs.docker.com/compose/install/).

2. Собери и запусти контейнеры:
```bash
docker compose up -d --build