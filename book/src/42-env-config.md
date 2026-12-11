# Переменные окружения и конфигурация

Kev настраивается обычными флагами CLI и небольшим набором `KEV_*` переменных. Переменные особенно важны для serving: один и тот же чекпоинт может вести себя по-разному в зависимости от backend, dtype, кэша и температуры.

## 42.1 Принцип

- **CLI флаги** — для обучения/оценки/разовых запусков.
- **ENV (`KEV_*`)** — для сервера, контейнера, Modal и воспроизводимого деплоя.
- **`head.pt`** — источник истины для архитектуры головы и калиброванной температуры.

Если значение задано и в env, и в коде есть дефолт, env обычно выигрывает. Но не полагайтесь на память: фиксируйте конфиг в команде запуска.

## 42.2 Serving и загрузка

| Переменная | Значение | Эффект |
|---|---|---|
| `KEV_BACKEND` | `auto`/`torch`/`mlx` | выбор backend загрузки |
| `KEV_DTYPE` | `bf16`/`fp32` | dtype весов/вычислений (где применимо) |
| `KEV_MERGE` | `0/1` | сливать LoRA в базу после загрузки |
| `KEV_FUSED` | `0/1` | fused Qwen3.5 kernels (CUDA путь) |
| `KEV_CUDA_GRAPHS` | `0/1` | CUDA graphs для decode/serve |
| `KEV_TEMPERATURE` | число | переопределяет температуру из checkpoint (`1.0` = raw logits) |
| `KEV_API_KEY` | строка | включает bearer auth для HTTP API |
| `KEV_PREFIX_CACHE` | int | размер prefix cache |
| `KEV_PREFIX_MIN_TOKENS` | int | минимальный prefix для кэширования |

Практика:

```bash
KEV_BACKEND=torch KEV_DTYPE=bf16 KEV_MERGE=1 \
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

Для отладки калибровки:

```bash
KEV_TEMPERATURE=1.0 uv run --extra serve python -m kev.serve --run runs/my/checkpoint --port 8009
```

## 42.3 Modal / infra

| Переменная | Назначение |
|---|---|
| `KEV_GPU` | тип GPU (`T4`, `L4`, `L40S`, `A100`, `H100`, `H200`, `B200` и т.д.) |
| `KEV_APP_NAME` | имя Modal app (изоляция окружений) |
| `KEV_REGION` | регион/профиль запуска (для deploy-скриптов/skills) |
| `HF_TOKEN` | доступ к gated/private моделям и датасетам |
| `AI_GATEWAY_API_KEY` | для `kev.jev` judge/eval путей |

Перед дорогим запуском проверяйте:

```bash
uv run modal token set --token-id ... --token-secret ...
uv run modal profile current
```

## 42.4 Training knobs

Большинство training-параметров задаётся флагами `python -m kev.train` (см. главу 38), но конфиг часто хранится в shell/Makefile:

```bash
BASE=Qwen/Qwen3.5-4B-Base
RUN=runs/my-delta
uv run python -m kev.train --base "$BASE" --data train.jsonl --init_from jaredpalmer/kev-4b --out "$RUN"
```

Важные флаги-конфиги:
- `--dtype/--weights_dtype` — память и численная стабильность;
- `--checkpointing` — экономия VRAM;
- `--batch/--accum` — эффективный batch;
- `--max_steps/--save_every_*` — контроль длинного прогона.

## 42.5 Конфиг-файлы и артефакты

| Файл | Что хранит |
|---|---|
| `head.pt` | веса головы, meta, temperature, calibration |
| `adapter_config.json` | LoRA конфиг |
| `training_args.json`/логи | параметры запуска (в run dir) |
| `report.json` / `rows.json` | оценка |
| `book/book.yaml` | структура книги |

Для serve checkpoint должен быть самодостаточным по метаданным: base, revision, head shape, temperature.

## 42.6 Рекомендуемые профили

### Локальная отладка (CPU/MPS)

```bash
KEV_BACKEND=auto KEV_DTYPE=fp32 \
uv run --extra serve python -m kev.serve --run runs/smoke --port 8009
```

### GPU serving

```bash
KEV_BACKEND=torch KEV_DTYPE=bf16 KEV_MERGE=1 KEV_CUDA_GRAPHS=1 \
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-9b --port 8009
```

### Production за прокси

```bash
KEV_API_KEY=secret KEV_PREFIX_CACHE=256 \
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

## 42.7 Ошибки конфигурации

- `dtype bf16` на CPU пути может не дать ожидаемого ускорения/поддержки.
- `KEV_TEMPERATURE` случайно оставлен `1.0` в production — вероятности не калиброваны.
- `--workers > 1` в uvicorn при одной GPU — лишние копии модели.
- Нет `HF_TOKEN` для private/gated ресурсов — падение при загрузке.
- Разный `base_revision` в train и serve — результаты не воспроизводятся.

## Упражнения

1. Поднимите сервер с `KEV_TEMPERATURE=1.0` и без него. Сравните ответы.
2. Зафиксируйте env-профиль для T4 и для CPU.
3. Найдите в своём run каталоге, где сохранены аргументы обучения.
4. Проверьте, какой backend выбран при `KEV_BACKEND=auto` на вашей машине.
