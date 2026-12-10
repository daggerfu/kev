# JSON-схемы API

Этот справочник фиксирует контракт `kev.serve` и `kev.api` в том виде, в каком он реализован в репозитории. Источник истины для полей и проверок — `kev/api.py`, маршруты и обработка ошибок — `kev/serve.py`, наблюдаемое поведение — `tests/test_api.py`. Если код и внешний документ расходятся, ориентируйтесь на код и на `uv run --extra serve python -m kev.serve --help`.

## A.1 Запрос `POST /v1/systemone`

Основной маршрут принимает JSON-объект `SystemOneRequest`. Поле `model` входит в контракт, но текущий сервер загружает один чекпоинт при старте и не переключает модель по этому полю; передавайте его для совместимости с TypeSafe SDK и для читаемых логов.

| Поле | Тип | Обязательное | Правило |
|---|---|---|---|
| `state` | `string \| object \| array \| number \| boolean \| null` | да | Свидетельство, которое оценивает модель. Перед кодированием разворачивается в текст функцией `render()` из `kev/api.py`. |
| `model` | `string` | нет | По умолчанию `kev-latest`. Сервер принимает это имя; в `/v1/models` также объявлен alias `jev-latest`. |
| `questions` | `object<string, Question>` | да | Минимум один вопрос. Ключ — ваш идентификатор ответа; модель читает содержимое вопроса, а не ключ. |

`JSONContent` в коде — это `str | dict | list | int | float | bool | None`. Такое же значение допускается в `instructions` и внутри `criteria`.

### Минимальный запрос

<!-- include: code/python/first_request.py -->

### Структурированный `state`

Объект и массив не передаются модели «как JSON-тип». `render()` сохраняет имена полей как метки, списки превращает в маркеры `-`, а вложенные структуры печатает с отступами. Это удобно для тикетов, политик и метаданных, но означает, что смысл структуры должен быть очевиден в развёрнутом тексте.

```json
{
  "state": {
    "ticket": {
      "channel": "email",
      "body": "I was charged twice. Please fix this ASAP."
    },
    "customer_tier": "pro"
  },
  "model": "kev-latest",
  "questions": {
    "billing": {
      "type": "noul",
      "instructions": "Is this ticket about billing?"
    }
  }
}
```

> **Ловушка.** Ключ вопроса стабилен для вашего кода, но не является инструкцией модели. Если вы переименуете `refund` в `needs_refund`, код клиента изменится, а решение модели — только косвенно, если вы одновременно поменяли `instructions` или `criteria`.

## A.2 Типы вопросов

В `kev/api.py` вопрос — это union `Noul | Choice | Score`. Все три типа компилируются в один pointer-механизм: `noul` превращается в два варианта, `choice` — в именованные варианты, `score` — в упорядоченные уровни.

| Тип | `criteria` | Ответ | Когда использовать |
|---|---|---|---|
| `noul` | Необязательный объект с ключами `true`/`false`, значения — описания | `noul`: вероятность `true` в диапазоне `[0, 1]` | Бинарное решение или проверка условия |
| `choice` | Обязательный объект `{option: description \| null}` | `choice`, `confidence`, `probabilities` по именам вариантов | Ровно один вариант из закрытого списка |
| `score` | Обязательный массив описаний уровней | `score`, `legend`, `probabilities` по индексам `"0".."K-1"`, `confidence` | Упорядоченная шкала, а не независимые классы |

### A.2.1 `noul`

```json
{
  "type": "noul",
  "instructions": "Is the customer explicitly asking for a refund?",
  "criteria": {
    "true": "The message asks for money back or reversal of a charge",
    "false": "The message does not ask for a refund"
  }
}
```

`criteria` у `noul` необязательна. Если она есть, код берёт описания ключей `false` и `true`; отсутствующий ключ превращается в обычный текст `no`/`yes`. Ответ содержит только тип и вероятность «да»:

```json
{
  "type": "noul",
  "noul": 0.9274
}
```

Число `0.9274` — это не процент точности модели на похожих задачах. Это вероятность, которую модель назначила варианту `true` для данного `state`.

### A.2.2 `choice`

```json
{
  "type": "choice",
  "instructions": "Which team should handle this message?",
  "criteria": {
    "billing": "Charges, invoices, refunds and payment problems",
    "returns": "Exchanges, wrong items and damaged goods",
    "technical": "App errors, integrations and account access",
    "other": "Anything that does not fit the categories above"
  }
}
```

Требования к `choice` в коде: `criteria` обязателен, число вариантов от 1 до 255 (`MAX_OPTIONS = 255`). Ключи объекта — стабильные имена вариантов. Значение может быть `null` или пустой строкой, тогда в текст варианта попадёт только имя.

Ответ:

```json
{
  "type": "choice",
  "choice": "billing",
  "confidence": 0.6132,
  "probabilities": {
    "billing": 0.7421,
    "returns": 0.1012,
    "technical": 0.0881,
    "other": 0.0686
  }
}
```

`probabilities` всегда keyed по именам вариантов в порядке критериев. `choice` — argmax по этим вероятностям. `confidence` для `K > 1` вариантов считается как `(p_max - 1/K) / (1 - 1/K)`; для одного варианта возвращается `1.0`. Это нормализованный отступ лучшего варианта от равномерного baseline, а не калиброванная точность.

### A.2.3 `score`

```json
{
  "type": "score",
  "instructions": "How urgently should a human respond?",
  "criteria": ["Routine", "Soon", "Immediate"]
}
```

`criteria` для `score` — упорядоченный список длиной от 1 до 255. Порядок важен: индекс 0 — самый низкий уровень, последний индекс — самый высокий. Ответ возвращает ожидание по индексам, легенду и распределение:

```json
{
  "type": "score",
  "score": 1.44,
  "legend": {
    "0": "Routine",
    "1": "Soon",
    "2": "Immediate"
  },
  "probabilities": {
    "0": 0.0012,
    "1": 0.5576,
    "2": 0.4412
  },
  "confidence": 0.7788
}
```

`score` — это `sum(i * p_i)`, а не номер выбранного класса. Значение `1.44` означает «между Soon и Immediate», а не «вариант номер 1.44». `confidence` для score — эвристика близости распределения к модальному уровню: `1 - E|level - mode| / (L - 1)` (комментарий в `kev/api.py` прямо называет её аппроксимацией, потому что точная формула TypeSafe не опубликована).

## A.3 Ответ `POST /v1/systemone`

Сервер собирает ответ в `Server._body()` (`kev/serve.py`).

```json
{
  "model": "kev-latest",
  "answers": {
    "route": { "type": "choice", "choice": "billing", "confidence": 0.61, "probabilities": {"billing": 0.74, "returns": 0.10, "technical": 0.09, "other": 0.07} },
    "refund": { "type": "noul", "noul": 0.93 },
    "urgency": { "type": "score", "score": 1.44, "legend": {"0": "Routine", "1": "Soon", "2": "Immediate"}, "probabilities": {"0": 0.00, "1": 0.56, "2": 0.44}, "confidence": 0.78 }
  },
  "usage": {
    "input_tokens": 101,
    "output_tokens": 161
  },
  "latency_ms": 495.0
}
```

| Поле | Смысл |
|---|---|
| `model` | Имя модели из запроса. |
| `answers` | Объект по ключам вопросов. Форма каждого значения определяется типом вопроса. |
| `usage.input_tokens` | Число токенов закодированного запроса (`len(enc["ids"])`). |
| `usage.output_tokens` | Токены сериализованного JSON `answers`, посчитанные тем же токенизатором; это не «сгенерированные токены», генерации нет. |
| `latency_ms` | Время модели для батча, в котором обслужен запрос. Это не полное время ожидания клиента в очереди. |

Все вероятности и производные скаляры сериализуются с округлением до 4 знаков (`round_prob` в `kev/api.py`). Округление выбрано так, чтобы сумма распределения оставалась в допустимой погрешности даже на максимуме в 255 вариантов.

## A.4 Дополнительные маршруты

### A.4.1 `POST /v1/systemone/permute`

Маршрут переставляет варианты одного `choice`-вопроса и прогоняет его несколько раз. Он полезен для диагностики чувствительности к порядку опций.

Запрос (`PermuteSystemOne`):

```json
{
  "request": {
    "state": "Refund requested after duplicate charge.",
    "model": "kev-latest",
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": null, "returns": null, "support": null}
      }
    }
  },
  "question": "route",
  "n_perm": 6,
  "seed": 0
}
```

Поля:

| Поле | Тип | Правило |
|---|---|---|
| `request` | `SystemOneRequest` | Обычный System One запрос. |
| `question` | `string` | Должен указывать на существующий вопрос типа `choice`; иначе `422`. |
| `n_perm` | `int` | От 1 до 64, по умолчанию 6. Каждый порядок — отдельный forward pass. |
| `seed` | `int` | По умолчанию 0. Детерминирует перестановки после первого прогона. |

Ответ содержит список прогонов, флаг стабильности argmax и разброс вероятностей по каждому варианту:

```json
{
  "runs": [
    {
      "order": ["billing", "returns", "support"],
      "probabilities": {"billing": 0.74, "returns": 0.16, "support": 0.10},
      "choice": "billing",
      "latency_ms": 18.1
    }
  ],
  "argmax_stable": true,
  "spread": {"billing": 0.03, "returns": 0.02, "support": 0.01}
}
```

`spread` считается как `max(prob) - min(prob)` по каждому ключу на всех прогонах. Это диагностическая метрика, а не гарантия калибровки.

### A.4.2 `POST /v1/systemone/separate`

Маршрут запускает каждый вопрос отдельным запросом к тому же `state`. Он нужен для сравнения packed-режима с отдельными проходами: ответы должны совпадать по смыслу с обычным `/v1/systemone`, а `latency_ms` и `usage.input_tokens` обычно растут, потому что проходов больше.

Запрос — обычный `SystemOneRequest`. Ответ имеет ту же форму `model/answers/usage/latency_ms`; `usage.input_tokens` и `latency_ms` суммируются по всем отдельным проходам, `output_tokens` считается по объединённому объекту `answers`.

### A.4.3 `GET /v1/models`

Маршрут возвращает список карточек. Сервер объявляет два имени: `kev-latest` и `jev-latest` (`MODEL_NAMES` в `kev/serve.py`). Второе имя удобно, когда TypeSafe SDK или существующий клиент использует `jev-latest` по умолчанию.

```json
{
  "models": [
    {
      "name": "kev-latest",
      "description": "Kev pointer head on Qwen/Qwen3.5-4B-Base, serving jaredpalmer/kev-4b at temperature 1.23",
      "release_date": "2026-...",
      "run": "jaredpalmer/kev-4b",
      "base": "Qwen/Qwen3.5-4B-Base",
      "lora": 16,
      "device": "cuda",
      "backend": "torch",
      "dtype": "torch.bfloat16",
      "temperature": 1.23,
      "cuda_graphs": {"enabled": true},
      "prefix_cache": {"size": 4, "min_state_tokens": 0, "hits": 10, "misses": 2, "cached_states": 2},
      "batches": {"count": 3, "requests": 12, "queued": 0}
    }
  ]
}
```

Поля `release_date`, `cuda_graphs`, размеры кэша и счётчики зависят от чекпоинта и состояния процесса. Не фиксируйте их в клиенте как константы; используйте только те, которые реально нужны вашему коду.

## A.5 Заголовки, авторизация и ошибки

`kev.serve` добавляет два заголовка на каждый ответ:

| Заголовок | Значение |
|---|---|
| `x-typesafe-request-id` | Значение из входного заголовка `x-typesafe-request-id`, если оно есть; иначе сгенерированный `uuid4().hex`. |
| `server-timing` | `app;dur=<ms>` — время внутри процесса сервера, полезно для отделения сети от модели. |

Авторизация включается только переменной окружения `KEV_API_KEY`. Если ключ задан, любой путь под `/v1` требует `Authorization: Bearer <KEV_API_KEY>`. Ошибка авторизации возвращается как JSON `{"detail": "missing or invalid API key; send Authorization: Bearer <KEV_API_KEY>"}` со статусом `401` и заголовком `www-authenticate: Bearer`.

Ошибки приложения:

| Статус | Когда возникает | Тело/источник |
|---|---|---|
| `401` | Нет или неверный bearer token при включённом `KEV_API_KEY` | JSON с `detail` из middleware в `kev/serve.py`. |
| `422` | Тело не прошло pydantic-валидацию; вопрос для `permute` не `choice`; запись не укладывается в лимиты кодирования | FastAPI/pydantic для схемы; `HTTPException(422, ...)` для бизнес-проверок и `ContextOverflow`. |
| `503` | Сервер останавливается и больше не принимает запросы в очередь | `HTTPException(503, "the server is stopping")`. |

Лимиты, которые чаще всего проявляются как `422` или отказ кодировать запись: `state` до 8192 токенов, ветка вопроса до 8192 токенов, packed-проход до 16384 токенов (`SERVE_MAX_STATE`, `SERVE_MAX_BRANCH`, `SERVE_MAX_PACKED` в `kev/model.py`). `n_perm` в `permute` ограничен диапазоном 1..64.

> **Практика.** Логируйте `x-typesafe-request-id`, исходный ключ вопроса и нормализованный ответ. При разборе инцидента этого достаточно, чтобы связать клиентский лог, HTTP-ответ и серверный trace без хранения сырого `state`.

## Упражнения

1. Возьмите `code/python/first_request.py` и добавьте второй `choice`-вопрос с вариантом `other`. Проверьте, что ключи `probabilities` совпадают с именами в `criteria`.
2. Отправьте запрос, где `state` — объект с вложенным списком. По правилам `render()` предскажите текст, который увидит модель, затем подтвердите догадку чтением `kev/api.py`.
3. Сформулируйте один и тот же маршрут как один `choice` и как три `noul`. Сравните, где проще ставить порог автоматизации.
4. Вызовите `/v1/systemone/permute` для вопроса с четырьмя вариантами и `n_perm=12`. Что для вашего продукта опаснее: большой `spread` или нестабильный `argmax`?
5. Запустите сервер с `KEV_API_KEY` и проверьте три случая: без заголовка, с неверным ключом, с верным ключом. Зафиксируйте статус-коды и заголовки ответа.
