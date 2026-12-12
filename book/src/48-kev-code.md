# Kev: устройство decision-модели в коде

Эта глава — практический walkthrough по коду Kev. Цель не пересказать весь репозиторий, а показать, как один запрос проходит путь `JSON -> record -> tokens -> hidden states -> logits -> answer`, и где в коде живут инварианты, о которых говорилось раньше.

Опираться будем на реальные файлы репозитория: `kev/api.py`, `kev/model.py`, `kev/train.py`, `kev/checkpoint.py`, `kev/serve.py`.

## 48.1 Карта модулей

| Модуль | Роль | Ключевые символы |
|---|---|---|
| `kev/api.py` | Контракт System One, рендер state, разбор ответов | `SystemOneRequest`, `to_record`, `render`, `question_keys` |
| `kev/model.py` | Токенизация/маски/row form/pointer head/forward | `encode`, `branch_mask_batch`, `rows_of`, `rows_form`, `PointerHead`, `DecisionModel` |
| `kev/train.py` | Training loop, loss | `training_requests`, `batch_loss`, `encode_batch`, `main` |
| `kev/checkpoint.py` | Загрузка/сохранение чекпоинта, backend selection | `Checkpoint`, `LoadOptions`, `read_meta`, `warm_start` |
| `kev/serve.py` | HTTP API, batching, prefix cache, CUDA graphs | `Server`, FastAPI routes |

## 48.2 Контракт: из запроса в record

`kev/api.py` принимает TypeSafe/System One-совместимый запрос и превращает его во внутреннюю запись. Это важно: и обучение, и serving используют один путь.

```python
# kev/api.py (фрагмент, с комментариями)
def to_record(req: SystemOneRequest) -> dict:
    # state может быть строкой или JSON-объектом; render() делает канонический текст.
    state = render(req.state)

    questions = []
    for q in req.questions:
        if q.kind == "choice":
            # Choice/Noul: варианты становятся текстами "key: description".
            opts = [f"{o.key}: {o.description}" for o in q.options]
            questions.append({"instr": q.instruction, "options": opts})
        elif q.kind == "score":
            # Score: варианты — уровни шкалы в фиксированном порядке.
            opts = [f"{level.value}: {level.label}" for level in q.levels]
            questions.append({"instr": q.instruction, "options": opts})
        ...
    return {"state": state, "questions": questions}
```

Идея: формат текста стабилен. Если training рендерит иначе, чем serving, модель видит другой distribution.

## 48.3 Encode: текст становится тензорами

`encode()` в `kev/model.py` — место, где появляется геометрия модели.

```python
# kev/model.py (упрощённо)
def encode(tok, rec, max_state=MAX_STATE, max_branch=MAX_BRANCH, strict=False, option_isolation=False):
    # 1) Пользовательский текст санитизируется: <|...|> нельзя подделать.
    state_tokens = user_tokens(tok, rec["state"])

    # 2) State обрезается (или падает в strict режиме).
    if strict and len(state_tokens) + 1 > max_state:
        raise ContextOverflow(...)
    S = [tok.convert_tokens_to_ids(SPECIAL[0])] + state_tokens[: max_state - 1]

    # 3) Для каждого вопроса строится branch: <q> instr <opt>... </opt> <decide>
    for k, q in enumerate(rec["questions"], start=1):
        instr = [q_id] + user_tokens(tok, q["instr"])
        spans = [[o_id] + user_tokens(tok, o) + [c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        # Ветка не обрезается молча: переполнение = ошибка.
        if len(br) > max_branch - len(S):
            raise ContextOverflow(...)

        # 4) Индексы ответа: где <decide> и где </opt> каждого варианта.
        decide_idx.append(...)
        opt_idx.append(...)

    return {"ids": ids, "seg": seg, "pos": pos, "opt": opt,
            "decide_idx": decide_idx, "opt_idx": opt_idx, "labels": ...}
```

Что здесь критично:

- `user_tokens()` защищает delimiters;
- state может truncation-иться, branch — нет;
- `seg`/`opt` потом питают mask;
- `decide_idx`/`opt_idx` — единственный «адрес» ответа.

## 48.4 Mask и row form

Для packed attention-only пути строится block-causal mask:

```python
causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))  # обычная causal mask
same = (s[:, None, :] == s[:, :, None]) | (s[:, None, :] == 0)          # same branch или state
allow = causal[None] & same & valid_key                                   # block-causal правило
```

Но hybrid Qwen3.5 (с Gated DeltaNet) не может честно соблюдать эту маску в packed-виде, поэтому:

```python
def rows_form(self, encs):
    # Hybrid backbone (Gated DeltaNet) не может честно выполнить packed block-causal mask.
    # Тогда каждый вопрос прогоняется отдельной causal row: state + question branch.
    return self.hybrid or max((len(e["ids"]) for e in encs), default=0) > SERVE_MAX_PACKED
```

Это одно из самых важных архитектурных решений Kev: корректность изоляции важнее packed-эффективности.

## 48.5 Pointer head: как логиты становятся ответом

Backbone даёт hidden state на каждый токен. Pointer head сравнивает состояние на `<decide>` с состояниями на `</opt>`.

```python
class PointerHead(nn.Module):
    def __init__(self, d, dp=256):
        super().__init__()
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)  # query/key projections
        self.scale = 1 / math.sqrt(dp)
        self.temperature = 1.0  # calibration temperature, применяется только в eval mode

    def forward(self, h_decide, h_opts):  # [d], [K,d] -> [K]
        z = (self.k(h_opts) @ self.q(h_decide)) * self.scale  # score каждого option
        # В обучении temperature=1 (raw logits). В eval можно делить на T для calibration.
        return z if self.training or self.temperature == 1.0 else z / self.temperature
```

Комментарий к сути:

- модель не генерирует текст ответа;
- она ставит score каждому варианту;
- `softmax(z)` даёт вероятности;
- температура меняет confidence, но не argmax.

## 48.6 Training loss

В `kev/train.py` типичный путь — cross-entropy по правильному варианту. Упрощённо:

```python
# kev/train.py (концептуальный фрагмент)
logits = model(enc)                 # pointer logits по options
loss = F.cross_entropy(logits, y)   # y = индекс правильного option

# Дополнительно могут включаться:
# - permutation KL (--perm_kl): logits до/после перестановки options должны быть согласованы
# - anchor KL (--anchor_w): не уходить слишком далеко от frozen base
# - RPS / smoothing / Brier / focal (в отдельных режимах экспериментов)
```

Практическая интерпретация:

- CE/NLL учит правильный класс;
- permutation/anchor регуляризуют поведение;
- calibration позже настраивается temperature на development rows.

## 48.7 Checkpoint: что сохраняется

`kev/checkpoint.py` отвечает за воспроизводимую загрузку. Важная идея: run dir или Hugging Face repo должен содержать всё нужное для той же модели.

Что обычно важно в checkpoint:

- `head.pt` — веса pointer head и metadata (`base`, `revision`, `head_dim`, `temperature`, опции обучения);
- adapter/weights в зависимости от режима (LoRA или full-weight);
- tokenizer/base model reference.

```python
# kev/checkpoint.py (смысловой фрагмент)
# LoadOptions управляет backend/dtype/merge/temperature/rows_per_pass и др.
# Checkpoint.resolve() понимает локальный путь и Hub id[@rev].
# Loader выбирает путь для LoRA vs full-weight checkpoint и не смешивает несовместимые режимы.
```

Это защищает от «загрузил веса, но не тот base/revision/режим».

## 48.8 Serving path

`kev/serve.py` оборачивает модель в FastAPI сервис:

- `POST /v1/systemone` — обычный запрос;
- `POST /v1/systemone/permute` — диагностика permutation;
- `POST /v1/systemone/separate` — row-form debug/diagnostic path;
- `GET /v1/models` — список/метаданные.

Внутри `Server`:

1. запрос валидируется (`SystemOneRequest`);
2. строится record через `api.to_record()`;
3. `encode()` делает токены;
4. выбирается packed/row path (`rows_form`);
5. pointer head возвращает logits;
6. API форматирует probabilities/confidence/answers.

Для производительности есть batching, prefix cache, optional CUDA graphs, fused kernels (когда доступны). Но correctness path должен совпадать с eager/reference.

## 48.9 Инварианты, которые нельзя ломать

1. **Один encode для train/serve.** Иначе train/serve skew.
2. **`user_tokens()` обязателен для user text.** Иначе delimiter injection.
3. **Branch isolation.** Вопросы не должны видеть друг друга.
4. **Hybrid => row form.** Packed mask не защищает DeltaNet state.
5. **Temperature только в eval/inference по смыслу calibration.** Training использует raw logits.
6. **Checkpoint metadata проверяется.** Base/revision/options должны совпадать ожиданиям.

## 48.10 Мини-карта для чтения кода

Если хотите понять Kev за один вечер, читайте в таком порядке:

1. `kev/api.py` — что такое запрос/ответ.
2. `kev/model.py` (`encode`, `branch_mask_batch`, `rows_form`, `PointerHead`) — как думает модель.
3. `kev/train.py` (`batch_loss`, `main`) — как она учится.
4. `kev/checkpoint.py` — как всё воспроизводимо загружается.
5. `kev/serve.py` — как это становится API.

## Упражнения

1. Найдите в `kev/model.py` место, где branch получает ошибку при переполнении. Почему state ведёт себя иначе?
2. Проследите путь одного Choice-вопроса от `to_record()` до `PointerHead.forward()`.
3. Найдите `rows_form()` и объясните, почему условие включает и hybrid, и слишком длинный packed запрос.
4. Где в checkpoint хранится temperature и почему она не меняет argmax?
5. Какой тест вы бы добавили, если бы меняли mask-логику?

## Источники

- Код Kev (этот репозиторий): `kev/api.py`, `kev/model.py`, `kev/train.py`, `kev/checkpoint.py`, `kev/serve.py`
- Контракт API: `tests/test_api.py`, `README.md`
- История/протокол: `PLAN.md`, `AGENTS.md`, `docs/model-cards/`
