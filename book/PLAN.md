# План книги «Kev и decision models»

Статус: черновик полной рукописи. Расширенные главы 39–44 и приложения C–G слиты 2026-12-11.
Дата: 2026-12-11 (первый план — 2026-12-10).
Автор: Jared Palmer / OpenCode. Язык книги: русский; код, команды, имена API — английский.

## 1. Результат

Один самодостаточный PDF-учебник: **≈275 страниц A4** (жёсткий минимум — 100), собранный из Markdown-исходников
в этом репозитории. Не пересказ README: книга ведёт от «что такое decision model» до собственного дообученного и
задеплоенного чекпоинта, с работающими примерами, разбором внутренностей Kev и отдельной главой про шахматы.

Целевой читатель — инженер, знающий Python и HTTP, с интересом к вероятностным алгоритмам, но не обязанный быть
ML-исследователем. Математика даётся обзорно, с числовыми примерами; главный упор — на практику.

## 2. Решения по книге

- **Язык:** русский. Термины `state`, `question`, `option`, `choice`, `noul`, `score`, `pointer head`, `temperature`,
  `ECE`, `Brier`, `AURC` остаются английскими и объясняются при первом появлении.
- **Математика:** одна вводная глава (8 стр.) + врезки в прикладных главах. Без теорем, доказательств и measure theory.
  Байес, categorical/softmax, энтропия/KL, LLN/CLT, Монте-Карло, bootstrap, proper scoring rules, калибровка — с
  числовыми примерами «на пальцах» и указанием, где именно это живёт в Kev.
- **Практика:** части III–IV — самые большие (≈95 стр. против ≈82 на теорию и внутренности).
- **PDF:** A4, светлая тема, HTML/CSS → WeasyPrint (согласовано). Шрифты Liberation Serif/Sans/Mono (кириллица есть
  в системе), код — Pygments. TOC с номерами страниц, колонтитулы, врезки, подписи к рисункам.
- **Версионирование:** в предисловии фиксируются git-коммит `kev`, ревизии чекпоинтов и дата прогонов. Числа в тексте
  берутся из committed-отчётов (`runs/*/report.json`, `docs/claims.json`), а не пересчитываются вручную.
- **GPU:** сейчас не нужен. Пишем и проверяем на CPU/маленькой модели. GPU понадобится только к главе 34 (delta
  training); сигнал и точный список прогонов — в разделе 10.
- **Каталог моделей (глава 2):** обзор всех decision-моделей категории `decision` в Ollama (14 имён на снимке
  2026-12-10), с честными оговорками. Размер,
  квантизация, контекст и модальность берутся из `ollama show`/`ollama list` на этой машине; качество — из
  опубликованных отчётов вендоров с указанием, на каком наборе оно получено; скорость — из локального замера
  `book/code/python/ollama_probe.py` плюс опубликованные цифры с указанием железа. Цифры разных вендоров не
  сводятся в одну колонку и не ранжируются между собой.

## 3. Структура книги

Уровни: ⚪ базовый, 🔵 продвинутый, ⚫ исследовательский (можно пропускать).

«Стр.» — оценка по текущим word counts (≈450 слов на страницу A4), а не измерение собранного PDF.

| Часть | Глава | Стр. | Ур. | Что внутри |
|---|---|---:|---|---|
| **0** | 0. Предисловие: как читать | 3 | ⚪ | Три уровня, структура репозитория, где данные и отчёты, пин версии |
| **I. Decision models** | 1. Что такое decision model | 5 | ⚪ | Генерация vs классификация vs извлечение; prefill-only; один forward pass; Jev/System One |
| | 2. Каталог decision-моделей в Ollama | 8 | ⚪ | 14 имён категории `decision`: параметры, квантизация, модальность, контекст; бенчмарки вендоров и почему их нельзя сравнивать; данные обучения; локальный замер; как выбрать |
| | 3. Контракт System One | 8 | ⚪ | `state`, `questions`, `noul/choice/score`, `answers`, `usage`; инварианты |
| | 4. Вероятностный минимум | 2 | ⚪🔵 | События, условная вероятность, Байес; случайные величины; categorical и softmax; энтропия, CE, KL; LLN/CLT; Монте-Карло, bootstrap, CI; proper scoring rules; argmax vs sampling |
| | 5. Анатомия decision-модели | 5 | 🔵 | State prefix, изолированные ветки, pointer readout по границам опций; packed vs rows |
| | 6. Вероятности, калибровка, селекция | 4 | 🔵 | ECE/Brier/NLL, reliability diagram, coverage@error, AURC, confident errors, температура, OOF/grouped CV |
| | 7. Инварианты и слабые места | 7 | 🔵 | Перестановка опций, изоляция, unknowable, длинный контекст, даты, галлюцинации vs уверенность |
| | 8. Когда decision-модель не нужна | 4 | ⚪ | Генерация, CoT, огромные пространства метк, строгая логика; чек-лист выбора |
| **II. Kev изнутри** | 9. Карта репозитория и поток данных | 6 | 🔵 | `record → encode → forward → pointer → answers`; `data/model/api/checkpoint` |
| | 10. Токенизация, делимитеры, маски | 6 | 🔵 | `<|fim_prefix|>`, `user_tokens`, `branch_mask`, `fits`, `MAX_*` |
| | 11. Модель, LoRA и pointer head | 6 | 🔵 | DeltaNet/attention, `lora_targets`, `PointerHead`, температура в `head.pt`, full-weight |
| | 12. Чекпоинты, LoadOptions и бэкенды | 5 | 🔵 | LoRA vs full, `Meta`, `weights_sha256`, `KEV_*`, MLX, fused, CUDA graphs |
| | 13. Serving | 6 | 🔵 | Один модельный поток, батчинг, prefix cache, маршруты, auth, лимиты |
| | 14. Метрики и оценка | 5 | 🔵 | `kev.benchmark`, `rows.json/report.json`, paired bootstrap, `kev.calibrate`, `kev.compare` |
| | 15. Research harness | 5 | ⚫ | Suites, `kev.experiment`, `kev.rounds`, регистрация, read-once |
| **III. Практика с Kev** | 16. Установка и первый запуск | 7 | ⚪ | `uv sync`, CPU/Mac/CUDA, первый запрос, выбор размера |
| | 17. HTTP API полностью | 6 | ⚪ | Все типы вопросов, structured state, criteria-объекты, ошибки, заголовки, батчинг, curl |
| | 18. Python: SDK и прямой API | 6 | ⚪🔵 | `TypeSafeClient`, `httpx`, `Checkpoint.load`, `encode/probs`, `to_record/to_answers`, async |
| | 19. Рецепты | 6 | ⚪ | Support triage, модерация, routing, Score-ранжирование, abstention, пороги автоматизации |
| | 20. Шахматы: decision-модель в игре | 5 | 🔵 | Ход как Choice, позиция как state, legal moves как опции, Score, game loop, валидация, турнир, ограничения |
| | 21. Сложные кейсы | 6 | 🔵 | Длинные политики, tool routing, code review, multi-question дашборд, пакетная обработка |
| | 22. Деплой и эксплуатация | 5 | 🔵 | FastAPI, Docker, GPU-sizing, Modal/`kev-deploy`, стоимость, наблюдаемость |
| **IV. Decision model с нуля** | 23. Проект: от задачи до датасета | 5 | ⚪ | Framing, state schema, вопросы, таксономия метк, split по state, утечки, baseline, критерии |
| | 24. Минимальная decision-модель на PyTorch | 8 | 🔵 | Своя модель с random init: токенизация, эмбеддинги, границы вариантов, pointer head, CE, температура, инференс |
| | 25. От игрушки к масштабу | 7 | 🔵 | Pretrained backbone, LoRA/full FT, batching, masks, mixed precision, три уровня масштаба, бюджет |
| | 26. Данные: сбор, генерация, разметка | 7 | ⚪ | Record, positive/negative/none, permutation, distractors, contrastive-пары, учителя, контаминация, splits |
| | 27. Обучение: лоссы, оптимизатор, мониторинг | 6 | 🔵 | CE, smoothing, Brier, focal, RPS, perm KL, anchor KL; AdamW, lr, batch, dtype, clipping, логи, early stopping |
| | 28. Калибровка и оценка своей модели | 7 | 🔵 | Температура на dev, OOF, reliability, coverage/AURC, bootstrap, test-once, error и slice analysis |
| | 29. Serving своей модели | 6 | 🔵 | Checkpoint format, `LoadOptions`, FastAPI, tokenization parity, batching, cache, quantization, health, versioning |
| | 30. Сквозной проект: support triage | 8 | 🔵 | 5 вопросов, 2–5k тикетов, baseline, delta, калибровка, bootstrap, порог, деплой, мониторинг |
| **V. Готовые модели** | 31. Decoder → decision model | 5 | ⚫ | Токенизатор и делимитеры, pointer head, LoRA/full FT, masks vs rows, loss, калибровка, serving |
| | 32. Encoder → decision model | 5 | ⚫ | Bidirectional attention, cross-encoder vs packed vs bi-encoder, pointer над span'ами/`[CLS]`, contrastive, Laya |
| | 33. Decoder, encoder или с нуля | 5 | 🔵 | Quality/latency/memory/cost/context/isolation, матрица решений, три сценария, рекомендация |
| | 34. Дообучение Kev: данные и delta | 6 | 🔵 | Workload extraction, convert/split/`plan_size`, `--init_from`, lr/replay/holdout, benchmark, compare, ошибки |
| | 35. Full-weight SFT и масштабирование | 6 | ⚫ | `--full_ft`, `MasterAdamW`, FSDP2, shared prefix, length sort, row budget, resume, память и стоимость |
| | 36. SmolLM2 и nanoGPT: decoder в decision model | 4 | ⚫ | Маленький decoder, random init vs pretrained, pointer head, обучение на CPU, сравнение с Kev |
| | 37. all-MiniLM и DistilBERT: encoder в decision model | 3 | ⚫ | Bidirectional encoder, cross-encoder на вариант, pooling, contrastive-пары, CPU serving, ограничения |
| | 39. Продвинутые лоссы и negative results | 5 | ⚫ | Anchors, perm KL, RPS, soft targets; раунд 3; статусы идей; как ставить ablation |
| | 40. Упаковка и запуск decision-модели в Ollama | 2 | ⚪ | Modelfile, `ollama create`, лимиты GGUF, локальный probe, команды |
| **VI. Справочник** | 38. CLI | 5 | ⚪ | `train`, `benchmark`, `experiment`, `rounds`, `autoresearch`, `serve`, `publish`, `calibrate`, `compare`, `jev` |
| | 41. Оценка, статистика и release | 6 | 🔵 | Paired bootstrap, размер выборки, guard'ы, test-once, release checklist, model card, claims, publish, rollback |
| | 42. Переменные окружения и конфигурация | 5 | ⚪ | `KEV_*`, `LoadOptions`, размеры, лимиты, dtype/merge/backend/fused/graphs/cache, Modal, приоритет |
| | 43. Troubleshooting | 7 | ⚪ | OOM, dtype, MPS, MLX, fla, CUDA graphs, hub auth, битые partitions, медленный сервер, NaN, resume, Ollama |
| | 44. Глоссарий | 5 | ⚪ | State, option, pointer head, temperature, flip rate, AURC, guard, delta, full FT, GGUF |
| **Приложения** | A. JSON-схемы API | 4 | ⚪ | Request/response, `permute`, `separate`, `/v1/models` |
| | B. Таблица suites | 3 | ⚪ | Назначение, partitions, trainable/eval-only, приватные зеркала |
| | C. Схема checkpoint | 3 | 🔵 | `head.pt`, `Meta`, температура, CV-отчёт, full-weight, что коммитить |
| | D. Шпаргалка | 3 | ⚪ | Команды, переменные, решения и пороги на одной странице |
| | E. Rounds и PLAN: как читать исследование | 4 | ⚫ | Регистрация, read-out, paired bootstrap, guards, test-once, архивный тег, как воспроизвести |
| | F. Ollama: команды, Modelfile и рецепты | 4 | ⚪ | 14 имён, установка, `/v1/systemone`, `ollama create`, probe, GGUF, диагностика |
| | G. Железо, память и стоимость | 5 | ⚪ | GPU/CPU memory table, latency, стоимость, sizing, квантизация |

Итого: **≈275 страниц** (3 + 43 + 39 + 41 + 54 + 41 + 28 + 26). Практика (III–IV) — 95 стр., теория и
внутренности (I–II) — 82 стр., готовые модели (V) — 41 стр., справочник (VI) — 28 стр., приложения — 26 стр.
Оценка по 124 154 словам текущей рукописи; финальная вёрстка уточнит число.

### Глава 2: каталог

Глава строится вокруг одной сводной таблицы и восьми коротких профилей. Состав:

1. **Сводная таблица** — модель, вендор, база, размеры, параметры, квантизация, контекст, модальность, лицензия,
   лимит вариантов. Источник: `ollama list` + `ollama show <model>` на машине с каталогом (снимок 2026-12-10,
   Ollama 0.40.21), плюс страницы моделей на ollama.com для лицензий и баз.
2. **Профили** — по одному абзацу на модель: кто сделал, на чём обучена, чем отличается, где сильна, где ломается.
3. **Бенчмарки** — JevBench у Kev, 13 публичных наборов Bespoke Labs у Nimble/Tev1, Jev Decision Index 0.2.1/0.3.2 у
   d1/d3, 11 наборов Perplexity у pplx-decider, Decision Index и Typesafe Evals у Clef. Отдельный раздел о том,
   почему эти числа нельзя ставить в одну колонку: разные наборы, разные метрики (точность / macro-F1 / выбор
   уровня), micro vs macro, эффект квантизации.
4. **Скорость** — опубликованные замеры вендоров (с указанием железа) и локальный замер `ollama_probe.py` на
   CPU-only контейнере; почему задержка на ноутбуке не переносится на сервер.
5. **Данные обучения** — открытые рецепты Tev1 (37 840 примеров, таблица источников), контрастивные пары Nimble,
   RLCD и ECE у Laya, человек-разметка, закрытые корпуса у остальных.
6. **Как выбрать** — таблица «ограничение → модель»: только текст, картинки, аудио, 16 языков, 421M на edge,
   255 вариантов, 64K контекст, открытые данные.

Снимок каталога фиксируется в тексте: количество тегов и размеры меняются, а выводы «кто меньше/быстрее» — нет.

#### Инвентарь: что установлено (снимок 2026-12-10)

Десять тегов, десять моделей, восемь команд. Эти строки — фактическая база главы; они же попадают в сводную
таблицу 2.2. Источник: `ollama list` + `ollama show <model>` (Ollama 0.40.21).

| Тег | Вендор | База | Параметры | Квант. | Файл | `num_ctx` | Вход | Лицензия |
|---|---|---|---:|---|---:|---:|---|---|
| `kev:latest` | Jared Palmer | Qwen3.5 | 9.0B | Q4_K_M | 5.6 ГБ | 73 728 | текст | Apache-2.0 |
| `nimble` | Bespoke Labs | Qwen3.5 | 9.0B | Q8_0 | 9.5 ГБ | 8 194 | текст | Apache-2.0 |
| `tev1:0.8b` | Together AI | Qwen3.5 | 772M | Q8_0 | 833 МБ | 8 192 | текст | Apache-2.0 + MIT |
| `clef` | Cloudflare | Qwen3.8 | 27.0B | Q4_K_M | 20 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `clef-flash` | Cloudflare | Qwen3.5 | 9.1B | Q8_0 | 10 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `d3` | vLLM Semantic Router | Qwen3.5 | 4.8B | Q8_0 | 5.8 ГБ | 4 096 | текст, изображения | Apache-2.0 |
| `pplx-decider` | Perplexity | Qwen3.8 | 26.9B | Q4_K_M | 17 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `d1` | Liquid AI | LFM2.5-VL | 2.7B | Q8_0 | 3.7 ГБ | 16 384 | текст, изображения | LFM Open License |
| `d1-omni` | Liquid AI | LFM2.5-Encoder | 380M | Q8_0 | 849 МБ | 16 384 | текст, изображения | LFM Open License |
| `laya` | Convai | ModernBERT-large | 421M | BF16 | 844 МБ | 512 | текст | Apache-2.0 |

Замер `ollama_probe.py` на CPU-only контейнере (2 vCPU, 12 ГБ RAM) покрывает четыре тега из десяти — `laya`,
`tev1:0.8b`, `d1-omni`, `d1`; остальные в память не влезают, и в главе это сказано прямо, а не замаскировано.
Результат лежит в `book/data/ollama-probe.json` и `book/data/ollama-probe.md`.

## 4. Математическое содержание (обзорно)

Глава 4 — единственная «чистая» теория; остальное — врезки по месту.

1. **События и условная вероятность.** Пространство исходов, независимость, формула Байеса на примере triage:
   P(категория | текст). Сразу оговорка: Kev не строит байесовскую posterior over parameters.
2. **Случайные величины.** Матожидание, дисперсия, Bernoulli и categorical; почему вероятность одного ответа — это
   параметр категориального распределения.
3. **Softmax и температура.** Логиты, `p_i = exp(z_i/T) / Σ exp(z_j/T)`; что делает T (не меняет argmax, меняет
   уверенность и Brier); числовой пример на 3 опциях.
4. **Энтропия, cross-entropy, KL.** Почему обучение — минимизация CE; KL в anchor loss и permutation KL; почему
   soft targets — это распределение, а не метка.
5. **Оценивание.** Выборка, LLN, CLT, стандартная ошибка; почему 656 вопросов дают ±1.7 п.п., а 89 — ±6 п.п.
6. **Монте-Карло и bootstrap.** Record-clustered bootstrap, 2,000 ресэмплов, seed 0; paired vs unpaired; почему
   нельзя сравнивать два прогона по средним без пар.
7. **Proper scoring rules.** Brier, log loss, почему accuracy — не proper rule и не видит калибровку; ECE как
   binning-эвристика и её смещение; reliability diagram.
8. **Селективное предсказание.** Coverage@error, AURC, confident error rate; как выбрать порог по калибровочному
   набору и почему нельзя по тесту.
9. **Стохастичность на инференсе.** Argmax vs categorical sampling (шахматы), permutation flips как мера
   неустойчивости, rotation averaging.
10. **Чего здесь нет.** Байесовские сети, MCMC, variational inference, measure theory — только упоминания и ссылки
    для дальнейшего чтения.

Врезки в прикладных главах: KL/RPS в главе 39, bootstrap и мощность в 41, температура и OOF в 28, sampling в 20.

## 5. Практические артефакты

- Полные примеры кода лежат в `book/code/` и **включаются в главы из файлов**, а не копируются в Markdown. Один
  источник — примеры не разъедутся с текстом.
- `book/code/python/`: SDK, httpx, прямой `Checkpoint`, батчинг, async, ротация опций, калибровка.
- `book/code/python/ollama_probe.py` + `book/data/ollama-probe.json`: один запрос, все установленные decision-модели,
  латентность и точность на 10 строках `smoke-v1` (список вариантов урезан до 25, чтобы прошли модели с лимитом 26).
  Глава 2 цитирует этот файл; скрипт перезапускается при изменении каталога или машины.
- `book/code/chess/`: Python-реализация шахматного цикла (не только TS-плейграунд), турнирный harness, метрики.
- `book/code/finetune/`: подготовка данных, `split_data`, запуск delta, оценка, сравнение, деплой.
- `book/code/serving/`: health-check, нагрузочный клиент, чтение `server-timing`, graceful errors.
- Каждая глава заканчивается упражнениями; к части IV — чек-лист «готов ли ваш датасет».

## 6. Rounds и PLAN (приложение E)

Коротко, но по делу:

- зачем регистрировать раунд до обучения и чтения;
- как устроен `experiments/rounds/r<N>.json`: studies, arms, parents, reads, rule, confirmation;
- как читать `runs/r<N>-readout/round<N>.json` и `r<N>-verdict`;
- paired record-clustered bootstrap: что такое «кандидат минус родитель» и почему критерии на границах интервалов;
- guards, sized-to-suite, test-once, «served against served»;
- архивный тег `research-archive-2026-09-24` и `KEV_ROUNDS_ROOT`;
- как воспроизвести read-out: `uv run python -m kev.rounds readout <spec>`;
- как читать PLAN.md: findings с evidence, negative results, «Next»;
- чего нельзя делать: читать test повторно, тренировать на eval-only, публиковать без Jared.

## 7. Структура репозитория

```
book/
  PLAN.md                    # этот файл
  AUTHORING.md               # контракт для авторов глав
  book.yaml                  # метаданные, порядок глав, версия
  src/
    00-preface.md
    01-decision-models.md
    ...
    44-glossary.md
    appendix-a-api.md
    ...
    appendix-g-hardware.md
  code/
    python/                  # first_request, ollama_probe, decoder_decision, encoder_decision
    chess/
    finetune/
    serving/
  data/                      # ollama-probe.json/.md
  assets/
    diagrams/*.dot           # Graphviz → SVG
    screenshots/
  theme/book.css             # A4, шрифты, колонтитулы, врезки
  fonts/                     # Liberation Serif/Sans/Mono
  build.py                   # Markdown → HTML → PDF
  tests/test_book_code.py    # Tier A: примеры без весов
  out/kev-book.pdf           # gitignored
```

Сборка:

```bash
# --no-project обязателен: без него uv ставит зависимости проекта (torch, CUDA) — это 50 минут
uv run --no-project --with weasyprint --with markdown-it-py --with pygments --with pyyaml \
  python book/build.py
uv run --no-project --with pytest python -m pytest book/tests -q
```

`build.py`: нумерация глав, TOC с номерами страниц (`target-counter`), колонтитулы, подсветка Pygments, врезки
«Совет / Ловушка / Под капотом», подписи, проверка битых ссылок и «сиротских» заголовков.

## 8. Проверка кода

- **Tier A (CI, CPU):** схемы API, `api.to_record`, разбор ответов, метрики на сохранённых `rows.json`, примеры без
  весов. Запускается в `book/tests`.
- **Tier B (локально, 0.8B):** `Checkpoint`, `smoke-v1`, prefix cache, MLX/torch parity, HTTP-примеры против
  локального сервера.
- **Tier C (GPU/Modal):** delta training 4B, опционально full-weight 27B, serving benchmark. Скрипты и ожидаемые
  выводы — в `book/code/`; прогон фиксируется в книге (команда, GPU, время, стоимость, git-коммит).

Правила:
- числа в тексте — только из `runs/*/report.json` или `docs/claims.json`; для книги добавляем `book/claims.json` и
  проверку `scripts/verify_claims.py`-совместимым способом;
- в предисловии — пин коммита и ревизий чекпоинтов;
- Tier A обязателен перед каждой сборкой PDF.

## 9. Визуальный язык

- A4, поля 22/20 мм, основной текст 10.5–11 pt Liberation Serif; код Liberation Mono 8.5–9 pt.
- Палитра как в `scripts/chartstyle.py`: чёрный текст, серые линии, один акцент.
- Graphviz (`dot` установлен): поток данных, packed vs rows, serving-батчинг, training pipeline, цикл шахматной
  партии, схема раунда.
- Графики: существующие `docs/kev-family.png`, `kev-benchmark*.png` + новые matplotlib-графики калибровки и
  reliability diagrams (генерируются из `rows.json`).
- Врезки: «Под капотом» (ML-читателю), «Практика» (команды), «Ловушка» (реальные ошибки из репозитория).

## 10. GPU: когда и зачем

**Для вёрстки и Tier A/B GPU не нужен.** Части I–III, каркас, вёрстка, Tier A и Tier B на 0.8B пишутся и
проверяются без него.

GPU понадобится, когда дойдём до **главы 34 (delta-обучение Kev)**. К этому моменту будет готово:

1. датасет и split (главы 23 и 26), скрипт обучения и ожидаемая схема `result.json`;
2. точная команда, `--init_from`, lr, replay, batch/accum, оценка времени и стоимости;
3. список прогонов: обязательный — delta Kev-4B на support-workload (H100, ~15 мин, ~$1–3); опциональные —
   full-weight 27B (8×H200, глава 35) и serving benchmark (глава 22);
4. чек-лист «что записать»: GPU, git-коммит, время, стоимость, `report.json`, `rows.json`, температура.

Сигнал будет такой: «Нужен GPU: глава 34, H100, ~15 минут, бюджет ~$3». Тогда подключаешь GPU (Modal или локальный
CUDA), я запускаю, записываю результаты в книгу и продолжаю.

Пока GPU нет — можно сделать всё остальное, включая шахматы на CPU (0.8B) и все примеры API.

## 11. Порядок работ

1. **Каркас и сборка** — `book/`, CSS, TOC, первая глава, PDF end-to-end; проверить кириллицу и шрифты.
2. **Части I–II** — теория, вероятность, внутренности; диаграммы и глоссарий параллельно.
3. **Часть III** — API, Python, рецепты, шахматы, деплой; Tier A и Tier B на 0.8B.
4. **Часть IV** — данные и дообучение; здесь запрашивается GPU (глава 34), затем калибровка и сквозной проект.
5. **Части V–VI и приложения** — готовые модели, справочники, troubleshooting, rounds/PLAN.
6. **Редактура и вёрстка** — единый голос, ссылки, page count, финальный PDF.

## 12. Критерии готовности

- PDF ≥ 100 страниц (ориентир 270–280), все ссылки живые, TOC и номера страниц корректны.
- Tier A зелёный; Tier B пройден на 0.8B; Tier C записан с провенансом.
- Каждая глава имеет цель, примеры и упражнения; ни одного числа без источника.
- Книга не дублирует README: README — быстрый старт, книга — обучение и понимание.
- Предисловие фиксирует версию `kev` и чекпоинтов.

## 13. Риски

| Риск | Снятие |
|---|---|
| Нет LaTeX | WeasyPrint (согласован), проверка в шаге 1 |
| Кириллица в PDF | Liberation шрифты уже есть; проверить встраивание на первой сборке |
| Примеры устаревают | include из файлов + Tier A в CI + пин коммита |
| Нет GPU вовремя | Tier B на 0.8B; GPU только для главы 25, сигнал заранее |
| «Вода» на 190 страниц | код-первый стиль, упражнения, запрет пересказа README, контроль по главам |
| Расхождение с репозиторием | ссылки на файлы-источники; `test_conventions` и `verify_claims` — арбитры |
