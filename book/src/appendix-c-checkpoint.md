# Схема checkpoint

Короткая шпаргалка по артефактам run/checkpoint в Kev.

## C.1 Минимальный состав

```text
runs/<name>/
  checkpoint/
    head.pt
    adapter_config.json          # LoRA run
    adapter_model.safetensors    # LoRA run
    config.json                  # full-weight run
    model*.safetensors           # full-weight run
  report.json                    # после benchmark
  rows.json
  predictions.jsonl
```

## C.2 `head.pt`

`head.pt` хранит состояние pointer head и метаданные (`Meta`).

Ключевые поля (концептуально):

| Поле | Смысл |
|---|---|
| `state_dict` / веса | параметры `PointerHead` |
| `base` | HF base model id |
| `base_revision` | revision/commit базы |
| `lora_rank`/targets | конфиг LoRA (для LoRA checkpoint) |
| `head_dim` | размер hidden/проекции головы |
| `temperature` | калиброванная температура для eval/serve |
| `temperature_fit` | отчёт калибровки (в т.ч. OOF/CV, если есть) |
| `weights`/format | LoRA vs full-weight маркер |

Точную схему и загрузку см. `kev/checkpoint.py`.

## C.3 Совместимость

Checkpoint совместим, если совпадают:
- base/revision (или ожидаемая совместимость);
- формат весов;
- размерность головы;
- tokenizer/special tokens контракт.

`kev.checkpoint` проверяет совместимость и падает с явной ошибкой при mismatch.

## C.4 Температура

- Температура применяется в eval/serve.
- `KEV_TEMPERATURE=1.0` — сырой logits путь.
- После нового чекпоинта температуру нужно пересчитать на calibration/development данных.

## C.5 Что коммитить

Коммитить можно: model card, метаданные, маленькие отчёты.
Не коммитить: большие веса, сырые датасеты/partitions, приватные артефакты.
