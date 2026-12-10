# CLI

Командная строка Kev — это не один бинарник, а набор модулей `python -m kev.<module>`. Каждый модуль решает одну задачу: обучить чекпоинт, оценить его на suite, сравнить два прогона, поднять сервер или выполнить зарегистрированный research-раунд. Если вы забыли флаг, начинайте с `--help`: реальные значения по умолчанию и допустимые choices живут в коде, а не в README.

Все команды ниже запускаются из корня репозитория. Для большинства путей важна текущая рабочая директория: `evals/`, `runs/`, `experiments/` и относительные пути к JSON/JSONL разрешаются от неё. Команды, которым нужен HTTP-сервер или GPU, прямо об этом говорят; команды оценки и калибровки обычно работают и локально, если есть чекпоинт и данные.

## 38.1 Как читать справочник

Почти у всех CLI есть общий шаблон.

```bash
uv run python -m kev.train --help
uv run python -m kev.benchmark --help
uv run python -m kev.rounds --help
```

Несколько правил экономят время:

- `--run` принимает локальный каталог прогона или Hub id. Для Hub можно закрепить ревизию как `org/name@tag` или `org/name@sha`; это использует `kev.checkpoint.resolve_run`.
- `--suite` указывает на каталог замороженного suite с `manifest.json`. `--data` указывает на ваш JSONL с размеченными запросами. У `kev.benchmark` нужно выбрать ровно одно из них.
- `--out` создаёт каталог с артефактами. Для `benchmark` и некоторых research-команд существующий каталог часто считается ошибкой: это защита от перезаписи evidence.
- `--device` обычно выбирается из `cpu`, `mps`, `cuda`; если флаг не передан, часть команд берёт `default_device()` (`cuda` -> `mps` -> `cpu`).
- Для тестовых partition нужен явный флаг `--allow-test`. Это не косметика: test читается один раз по протоколу проекта.

> **Ловушка.** Не подменяйте `--suite` каталогом с «похожими» JSONL. Замороженный suite — это контракт: manifest, sha256, политика train/eval-only, контекст и разбиения. Если нужна своя размеченная выборка, используйте `--data`.

## 38.2 Обучение: `python -m kev.train`

`kev.train` обучает pointer head и либо LoRA-адаптер, либо весь text backbone (`--full_ft 1`). Источник данных выбирается одним из трёх способов: `--suite` (его training partition), `--data your.jsonl`, либо синтетическая сборка из public sources по `--n_per_source`. Можно совместить `--data` и `--suite` с `--replay N`, чтобы подмешать записи из suite в delta-fine-tune.

Минимальные команды из `AGENTS.md`:

```bash
# sanity run, ~1 minute
uv run python -m kev.train --n_per_source 40 --accum 4 --out runs/smoke

# released 4B/9B recipe shape
uv run python -m kev.train --suite evals/v7/decision-v7 --base Qwen/Qwen3.5-4B-Base --base_revision <sha> \
  --epochs 2 --lr 5e-5 --batch 4 --accum 2 --dtype bf16 --checkpointing 1 --p_none_pair 0.25 --device cuda --out runs/kev-4b

# delta fine-tune
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b \
  --epochs 2 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --out runs/mine
```

### Базовые флаги

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--base` | `Qwen/Qwen3-0.6B-Base` | Базовая модель Hugging Face. Для delta должна совпадать с чекпоинтом в `--init_from`. |
| `--base_revision` | пусто | Полный commit SHA базы, если suite его не закрепляет. |
| `--suite` | нет | Каталог замороженного suite; train берёт его training partition. |
| `--data` | пусто | JSONL с размеченными запросами (альтернатива или дополнение к suite). |
| `--replay` | `0` | С `--data` и `--suite`: подмешать N записей из training partition suite. |
| `--out` | `runs/kev` | Каталог прогона. Существующий каталог нельзя перезаписывать без `--resume 1`. |
| `--device` | auto | `cpu`, `mps` или `cuda`. |
| `--seed` | `0` | Seed для Python/torch/перемешивания. |
| `--n_per_source` | `1000` | Размер синтетической сборки, когда train строит public records на лету. |

### Оптимизация и форма батча

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--epochs` | `1` | Число эпох. |
| `--lr` | `2e-4` | Learning rate для LoRA/обучаемых параметров backbone. Для delta обычно меньше, например `2e-5`. |
| `--head_lr` | `0.0` | Отдельный LR для pointer head; `0` означает «как `--lr`». |
| `--weight_decay` | `0.01` | Weight decay AdamW для LoRA и head. |
| `--batch` | `1` | Записей на micro-batch. При `--length_sort 1` это средний размер. |
| `--accum` | `8` | Micro-batches на optimizer step (на rank). |
| `--dtype` | `fp32` | `bf16` включает autocast forward на CUDA; требует `--device cuda`. |
| `--weights_dtype` | `fp32` | Тип замороженных/обучаемых весов backbone. Для full-weight нужен `bf16`. |
| `--checkpointing` | `0` | Gradient checkpointing (`0/1`). Экономит память, стоит временем. |
| `--max_state` | значение `MAX_STATE` | Лимит state-токенов на training record; допускается диапазон от `MAX_STATE` до `MAX_TRAIN_STATE`. |

### Архитектура и режимы

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--lora` | `16` | Ранг LoRA. |
| `--lora_targets` | `all` | `all`, `dense`, `attn`, `qv`; на гибридных базах `dense` исключает DeltaNet-проекции. |
| `--head_dim` | `256` | Размер скрытого слоя pointer head. |
| `--option_isolation` | `0` | Изолировать option spans как sub-branches (`0/1`). |
| `--special_embeddings` | `0` | Обучать embeddings пяти delimiter-токенов (`0/1`). |
| `--init_from` | пусто | Warm-start LoRA+head из run dir или Hub id. Для full-weight warm-start нужен full-weight checkpoint. |
| `--full_ft` | `0` | Полное дообучение text backbone + head (`0/1`). |
| `--shared_prefix` | auto | Для гибридных баз: считать state один раз и ветвить вопросы от него. По умолчанию включается для `--full_ft 1`. |
| `--length_sort` | `0` | Балансировать micro-batches по padded length (`0/1`). |
| `--row_budget` | `0` | Лимит padded row tokens на pass; `0` = весь micro-batch. |

### Потери, аугментации и mix

Потери: `--perm_kl`/`--perm_frac` добавляют KL между перестановками вариантов; `--ord_w` включает RPS для `score`; `--anchor` и `--anchor_w` тянут распределение к frozen-base zero-shot targets; `--label_smoothing`, `--brier_w`, `--focal_gamma` — взаимоисключающие модификаторы hard-label CE (одновременно можно выбрать не больше одного).

Аугментации и состав данных: `--p_none`, `--p_none_distract`, `--p_distract`, `--p_none_pair`, `--synthetic_repeat`, `--public_frac`, `--train_sources`, `--holdout`. Для `--anchor_sources` можно ограничить anchoring подмножеством trainable sources.

### Resume и длинные full-weight прогоны

Для full-weight запусков доступны `--max_steps`, `--save_every_steps`, `--save_every_minutes`, `--resume 1`, `--stop_after N`. Resume-point пишется в `<out>/resume`; продолжение должно использовать те же аргументы и тот же world size. Под `torchrun` каждый rank использует свой CUDA-device; логи пишет rank 0.

```bash
torchrun --standalone --nproc_per_node 8 -m kev.train \
  --full_ft 1 --weights_dtype bf16 --dtype bf16 --checkpointing 1 \
  --shared_prefix 1 --length_sort 1 --row_budget 8192 \
  --save_every_minutes 60 --resume 1 --out runs/sft-27b
```

> **Практика.** Перед дорогим запуском прогоните маленький smoke на той же машине: `--n_per_source 40 --accum 4 --out runs/smoke`. Он проверяет не качество, а то, что окружение, токенизатор, устройство и формат данных совместимы.

## 38.3 Оценка: `python -m kev.benchmark`

`kev.benchmark` прогоняет predictor по frozen suite или вашему JSONL и пишет каталог с `predictions.jsonl`, `rows.json` и `report.json`. Для локального чекпоинта используется `--run`; для любого System One endpoint — `--remote`.

```bash
uv run python -m kev.benchmark --run runs/kev-4b/checkpoint --suite evals/v4/transfer-v4 --out runs/kev-4b-transfer
uv run python -m kev.benchmark --run jaredpalmer/kev-4b --suite evals/v7/decision-v7 --split development --out runs/kev-4b-dev
uv run python -m kev.benchmark --remote http://127.0.0.1:8009 --remote-model kev-latest --suite evals/v7/decision-v7 --out runs/remote-dev
uv run python -m kev.benchmark --run runs/mine --data heldout.jsonl --out runs/mine-eval
```

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--run` | нет | Локальный checkpoint dir или Hub id. |
| `--remote` | нет | Base URL System One-compatible endpoint. Ровно один из `--run`/`--remote`. |
| `--remote-model` | `kev-latest` | Имя модели в remote-запросе. |
| `--remote-concurrency` | `1` | Сколько remote-запросов держать в полёте; порядок строк сохраняется. |
| `--suite` | нет | Каталог frozen suite. |
| `--data` | нет | Ваш JSONL; альтернатива `--suite`. |
| `--split` | `development` | Partition suite: `development`, `calibration`, `train`. |
| `--allow-test` | `false` | Единственный способ читать locked test partition. |
| `--date_facts` | `false` | Применить `kev.api.with_date_facts` к каждому state перед scoring. |
| `--rotations` | `1` | Усреднить каждый choice по N циклическим перестановкам вариантов. |
| `--device` | auto | Устройство для локального predictor. |
| `--out` | обязателен | Каталог результатов; не должен существовать. |

Remote-режим полезен для проверки совместимости endpoint, но помните про ограничения: NLL из вероятностей зависит от floor, а latency по сети нельзя сравнивать с локальной CPU/GPU latency. Для локального predictor `LoadOptions` читаются из `KEV_*` env (см. главу 39).

## 38.4 Калибровка и сравнение

`kev.calibrate` не меняет чекпоинт. Он читает `rows.json` и строит отчёт о четырёх arms: `raw`, `shipped`, `workload` (in-sample fit) и `workload_oof` (group-disjoint out-of-fold). Это ответ на вопрос «поможет ли своя температура на этом workload».

```bash
uv run python -m kev.calibrate --rows runs/kev-9b-wanli-v1/rows.json --out runs/kev-9b-wanli-v1/calibration.json
```

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--rows` | обязателен | `rows.json` от `kev.benchmark`. |
| `--out` | рядом с rows | Путь к JSON-отчёту (`calibration.json` по умолчанию). |
| `--folds` | `5` | Число fold для OOF. |
| `--seed` | `0` | Seed разбиения. |
| `--samples` | `1000` | Число bootstrap samples для paired delta. |

`kev.compare` сравнивает два каталога с `report.json`/`rows.json` на одном и том же suite. Он проверяет совпадение `suite_sha256`, считает paired bootstrap для `nll/acc/brier`, печатает task-таблицу и сохраняет JSON с caveats.

```bash
uv run python -m kev.compare --candidate runs/candidate --reference runs/baseline --out runs/compare.json
```

Аргументы минимальны: `--candidate`, `--reference`, `--out`. Используйте его после того, как оба прогона уже посчитаны; команда не запускает benchmark сама.

## 38.5 Исследовательский контур: `kev.experiment`, `kev.rounds`, `kev.autoresearch`

Эти команды нужны не для обычного fine-tune пользователя, а для воспроизводимых research-раундов.

`kev.experiment` запускает config-only study по JSON plan. План содержит 1..8 trial, каждый trial меняет только allowlisted параметры. Команда обучает, подгоняет температуру на calibration partition, оценивает development partition и пишет provenance/ledger.

```bash
uv run python -m kev.experiment --plan experiments/foo.json --suite evals/v7/decision-v7 --out runs/foo
uv run python -m kev.experiment --aggregate --out runs/foo
uv run python -m kev.experiment --plan experiments/foo.json --suite evals/v7/decision-v7 --out runs/foo --resume
```

Полезные флаги: `--plan`, `--suite`, `--out`, `--device`, `--aggregate`, `--resume`, `--wait-pid PID`, `--transfer <suite>`, `--existing trial=path` (для legacy checkpoint). Без `--aggregate` нужны `--plan` и `--suite`.

`kev.rounds` — движок зарегистрированных раундов. Spec живёт в `experiments/rounds/r<N>.json` и коммитится до training/read.

```bash
uv run python -m kev.rounds validate experiments/rounds/r19.json
uv run python -m kev.rounds launch experiments/rounds/r19.json
uv run python -m kev.rounds watch experiments/rounds/r19.json
uv run python -m kev.rounds launch-reads experiments/rounds/r19.json --arms 4b-control,9b-control
uv run python -m kev.rounds readout experiments/rounds/r19.json
uv run python -m kev.rounds confirm experiments/rounds/r19.json --stage tests --arm 4b-control
```

Подкоманды: `validate`, `launch`, `watch`, `launch-reads`, `readout`, `confirm`. У `launch-reads` есть `--arms`, `--stage`, `--arm`; у `confirm` обязательны `--stage` и `--arm`. Архивные раунды (`archive` в spec) можно валидировать, но нельзя запускать из checkout без их evidence.

`kev.autoresearch` автоматизирует только безопасную часть: запуск зарегистрированных раундов до read-out под бюджетом. Он не делает confirm.

```bash
uv run python -m kev.autoresearch session experiments/rounds/r19.json --spend-start 1377 --spend-cap 300
uv run python -m kev.autoresearch leaderboard
uv run python -m kev.autoresearch release-check --study X
uv run python -m kev.autoresearch compare --studies a,b --reference runs/<study>/<trial>
```

## 38.6 Сервинг и публикация

`kev.serve` поднимает FastAPI sidecar с одним загруженным чекпоинтом.

```bash
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
uv run --extra serve python -m kev.serve --run runs/mine --port 8009
```

| Флаг | По умолчанию | Назначение |
|---|---:|---|
| `--run` | `runs/kev` | Checkpoint dir или Hub id. Если локального пути нет, берётся `--fallback`. |
| `--fallback` | `runs/smoke` | Локальный fallback, когда `--run` не найден как каталог. |
| `--port` | `8008` | Порт HTTP-сервера. |

Маршруты: `POST /v1/systemone`, `POST /v1/systemone/permute`, `POST /v1/systemone/separate`, `GET /v1/models`. Сервер биндится на `127.0.0.1`. Auth, prefix cache, CUDA graphs, fused kernels и точность настраиваются через `KEV_*` env (глава 39).

`kev.publish` загружает run в Hugging Face Hub. Перед публикацией нужен `hf auth login`; без явной просьбы владельца репозитория публиковать ничего нельзя.

```bash
uv run python -m kev.publish --run runs/kev-4b --repo jaredpalmer/kev-4b --card docs/model-cards/kev-4b.md
uv run python -m kev.publish --run runs/candidate --repo jaredpalmer/kev-4b --card docs/model-cards/kev-4b.md --revision candidate --tag r19-candidate
```

| Флаг | Назначение |
|---|---|
| `--run` | Каталог run/checkpoint для загрузки. |
| `--repo` | Hub repo, например `jaredpalmer/kev-4b`. |
| `--card` | Markdown model card, который станет `README.md`. |
| `--message` | Commit message; по умолчанию генерируется из run/base/метрик. |
| `--private` | Создать/использовать private repo. |
| `--tag` | Создать tag на загруженном коммите. |
| `--revision` | Загрузить в branch/revision вместо main. |

`publish` сам решает, что считать весами: для LoRA-checkpoint грузятся adapter-файлы, для full-weight — `config.json`, index и safetensors shards.

## 38.7 Справочные и устаревшие команды

`kev.jev` — внешняя reference-оценка Jev через Vercel AI Gateway. Ей нужен `AI_GATEWAY_API_KEY` или явный `--provision-scope`. Ограничения по умолчанию консервативны: `--budget 0.1`, `--max-calls 700`; код допускает budget до 5 и до 5000 calls, но поднимать их нужно осознанно.

```bash
AI_GATEWAY_API_KEY=... uv run python -m kev.jev --suite evals/v7/decision-v7 --out runs/jev-dev
```

`kev.evaluate` — legacy-прототип. Он полезен только для исторических smoke/baseline сценариев; для релизов и честных сравнений используйте `kev.benchmark`.

В `scripts/` есть отдельные утилиты (`calibrate_checkpoint.py`, `serving_bench.py`, `mlx_parity.py`, builders suite, plots). У них нет единого CLI-контракта уровня `kev.*`; перед запуском смотрите docstring и `--help` конкретного скрипта.

## Упражнения

1. Запустите `uv run python -m kev.train --help` и найдите три флага, которые нельзя комбинировать с `--row_budget`. Сверьте ответ с `kev/train.py`.
2. Поднимите локальный сервер на порту 8009 и выполните `uv run python -m kev.benchmark --remote http://127.0.0.1:8009 --suite <small-suite> --out runs/remote-smoke`. Какие поля в `report.json` отличаются от локального прогона?
3. Возьмите любой `rows.json` и запустите `kev.calibrate` дважды: с `--folds 5` и `--folds 10`. Изменились ли `workload_temperature` и `workload_oof`?
4. Сравните два каталога через `kev.compare`. Найдите в JSON caveat про floor для NLL и объясните, когда он важен.
5. Выполните `uv run python -m kev.rounds validate experiments/rounds/r19.json`. Какие проверки проходят до попытки чтения строк?
6. Для своего датасета составьте команду `kev.train` с `--data`, `--init_from` и `--replay`. Объясните, зачем нужен replay в delta fine-tune.
7. Запустите `kev.benchmark` с `--rotations 6` на маленьком choice-наборе. Посмотрите, появился ли блок permutation/rotation-эффекта в отчёте и как он интерпретируется.
