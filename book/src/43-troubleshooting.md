# Troubleshooting

Эта глава — короткий список симптомов, причин и первых действий. Начинайте с самого дешёвого теста: маленький вход, один процесс, известный checkpoint, явный device.

## 43.1 Установка и окружение

### `uv`/зависимости не ставятся

Симптом: долгая установка или конфликт.

Действия:

```bash
uv sync --extra serve
uv run python -V
```

Для сборки книги не используйте проектный env, если он тянет тяжёлые ML-зависимости:

```bash
uv run --no-project --with weasyprint --with markdown-it-py --with pygments --with pyyaml python book/build.py
```

### Нет доступа к Hugging Face

Симптом: 401/403/ gated repo.

```bash
huggingface-cli login
export HF_TOKEN=...
```

## 43.2 CUDA / GPU

### `torch.cuda.is_available()` = False

Проверьте:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Причины: CPU-only wheel torch, нет драйвера, контейнер без GPU-пасстру.

### OOM

Симптом: `CUDA out of memory`.

Действия по порядку:
1. уменьшить batch;
2. включить `--checkpointing 1`;
3. снизить `--dtype`/`--weights_dtype` до поддерживаемого экономного режима;
4. уменьшить длину state/число вариантов;
5. взять меньшую базу (SmolLM2-135M вместо 1.7B, Kev-4B вместо 9B).

### Странная скорость

- первый запрос медленный — прогрев/загрузка;
- сравнивайте warm latency;
- не меряйте на крошечном промпте и не переносите число на длинный state.

## 43.3 Ollama

### `ollama: command not found` / сервер не отвечает

```bash
ollama --version
curl -s http://127.0.0.1:11434/api/tags
```

Если API не отвечает, запустите сервис Ollama.

### Модель не видна

```bash
ollama list
ollama pull kev
```

### `/v1/systemone` возвращает ошибку формата

Проверьте:
- `model` существует;
- `questions` содержит `type/instructions`;
- `choice/score` имеют `criteria`;
- `noul` не требует options.

### После `ollama create` модель не ведёт себя как decision

Проверьте эталон:

```bash
ollama show kev --modelfile
ollama show my-model --modelfile
```

Обычный GGUF LLM без decision runtime не станет pointer decision model. Для кастомного PyTorch head используйте свой HTTP `/v1/systemone` или Kev server.

## 43.4 Serving Kev

### Порт занят

```bash
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8010
```

### Ответы отличаются от ожидаемых

Проверьте:
- тот же checkpoint/revision;
- `KEV_TEMPERATURE` не переопределён;
- тот же `state/questions` рендеринг;
- не сравниваете raw и calibrated режим.

### Медленно на длинных states

- включите prefix cache (`KEV_PREFIX_CACHE`);
- фиксируйте стабильный prefix;
- смотрите длину state в токенах;
- для длинных документов используйте подходящую модель (4B/9B/27B по бюджету).

## 43.5 Training

### Loss не падает

Проверьте в таком порядке:
1. метки правильного типа (`bool`/key/index);
2. данные читаются и перемешиваются;
3. `option_pos/decide_pos` указывают на правильные токены;
4. lr не слишком маленький/большой;
5. вы не обучаете только head там, где нужен LoRA.

### Модель всегда выбирает один класс

- дисбаланс меток;
- класс отсутствует в train;
- слишком высокий learning rate;
- утечка шаблона в state.

### Хорошо на train, плохо на dev

- утечка по шаблону/дубликатам;
- test/dev не из того распределения;
- переобучение на маленьком наборе.

## 43.6 Качество и калибровка

### Высокая accuracy, плохая уверенность

Калибруйте температуру на holdout:

```bash
uv run python -m kev.calibrate --rows runs/my/rows.json
```

### Уверенные ошибки

Смотрите срезы по типам вопросов и длине state. Часто причина в данных, а не в loss.

### Разные ответы при перестановке вариантов

Сделайте permutation audit. Если flip rate высокий — нужен `perm_kl` или исправление данных/рендера.

## 43.7 Быстрый диагностический набор

```bash
# GPU
python -c "import torch; print(torch.cuda.is_available())"

# Ollama
ollama list

# Kev tests (лёгкие)
uv run --extra serve python -m pytest tests/test_unit.py -q

# smoke serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

Если все четыре шага проходят, проблема почти всегда в данных, конфиге или ожиданиях от метрики.
