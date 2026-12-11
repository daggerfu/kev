# Rounds и PLAN: как читать исследование

В репозитории есть прошлое, которое нельзя переписать. Оно лежит в `PLAN.md`, в `experiments/rounds/r<N>.json` и в отчётах `runs/`. Исследовательский раунд — это не постфактум-объяснение, а зарегистрированный до результата контракт: что обучаем, с чем сравниваем, на каких строках, по какому правилу и что считается успехом. Если вы читаете чужой раунд, вы должны уметь восстановить его решение, не спрашивая автора.

Это приложение — карта такого чтения. Оно опирается на `kev/rounds.py`, `kev/autoresearch.py`, `docs/autoresearch.md`, `tests/test_rounds.py` и на сам `PLAN.md`. Числа и критерии ниже — из раунда 19, живого раунда на main; прошлые раунды устроены так же, но их evidence лежит на архивном теге.

## E.1 Зачем регистрировать до обучения

Причина не в бюрократии. Если правило записано после результата, почти всегда можно найти метрику, на которой кандидат лучше. Достаточно перебрать accuracy, Brier, ECE, coverage, AURC — и один из них «значимо» сдвинется. Регистрация убирает эту свободу: commit time спеки и есть время решения, а не время, когда стало известно, что выиграло.

В Kev это закреплено дважды. `PLAN.md` содержит секцию раунда с датой регистрации. `experiments/rounds/r<N>.json` содержит то же правило в машиночитаемом виде. `kev.rounds validate` проверяет, что spec хорошо сформирован, планы валидны, родительские reads существуют, а бюджет не меньше admission bound. `launch`/`watch` отказываются работать с записью, у которой есть `archive`.

```bash
uv run python -m kev.rounds validate experiments/rounds/r19.json
uv run python -m kev.rounds readout  experiments/rounds/r19.json
```

> **Ловушка.** Раунд без `archive`, у которого не хватает строк или планов, — это не «частичный архив», а сломанный spec: `validate` перечислит missing в `problems`, и launch не пройдёт. Для записей прошлого есть отдельное поле `archive`; оно превращает отсутствие файлов в `archived`, а не в ошибку.

## E.2 Анатомия spec

Spec — JSON-объект. Верхний уровень описывает раунд, ниже — studies, reads, parents, arms, rule, confirm.

| Ключ | Что задаёт |
|---|---|
| `round`, `registered` | Номер и место регистрации (текстовая ссылка на PLAN.md). |
| `archive` | Git-тег с evidence прошлого раунда; у нового раунда отсутствует. |
| `gpu`, `app` | GPU и `KEV_APP_NAME` для запусков. |
| `studies` | По одному `modal_app.py::study`: plan, suite, transfer, gpu, timeout, budget. |
| `reads` | Тег → suite и flags, либо `entrypoint: "locked_test"` + decision suite. |
| `read_timeout`, `locked_args` | Переопределения таймаутов и аргументов locked-read для размера. |
| `parents` | Имя → trial, checkpoint (если его нет на volume), reads (где лежат строки). |
| `arms` | Имя `<size>-<label>` → trial, parent, reads?, `select: false` для атрибуции. |
| `arm_reads` | Шаблон каталога reads плеча. |
| `drop_ids` | Записи, выпадающие с обеих сторон сравнения. |
| `rule` | Панели, unknowable, критерии, rank. |
| `confirm` | Стадии подтверждения с собственными reads и критериями. |

Команда плеча — это **config-only delta trial**: меняется один фактор относительно родителя, данные и бюджет по возможности те же. В раунде 19 три плеча: `27b-lr2e6`, `27b-lr5e6` и `27b-olddata`. Первые два отличаются LR, третий — атрибуционный: те же настройки, что у `27b-lr5e6`, но на старом наборе данных. Он сообщается, но `select: false`, поэтому никогда не станет кандидатом.

Вот сокращённый фрагмент `r19.json` (значения настоящие, структура упрощена):

```json
{
  "round": 19,
  "registered": "PLAN.md > Round 19 ... (before any training or read)",
  "gpu": "H200",
  "studies": {
    "r19-27b-lr5e6": {
      "plan": "experiments/round19/lr5e6.json",
      "suite": "evals/sft-v1",
      "transfer": "evals/v4/transfer-v4",
      "gpu": "H200:8", "timeout": 28800, "budget": 988
    }
  },
  "reads": {
    "breadth": {"suite": "evals/breadth-v1"},
    "hard": {"suite": "evals/hard-v1"},
    "locked": {"entrypoint": "locked_test", "decision": "evals/v7/decision-v7"}
  },
  "parents": {
    "27b": {
      "trial": "runs/r6-27b-v2/01-trial-1",
      "checkpoint": "jaredpalmer/kev-27b@01b81998...",
      "reads": {"breadth": "runs/breadth-v1-kev-27b", "hard": "runs/hv1-27b"}
    }
  },
  "arms": {
    "27b-lr5e6": {"trial": "runs/r19-27b-lr5e6/00-trial-0", "parent": "27b"},
    "27b-olddata": {"trial": "runs/r19-27b-olddata/00-trial-0", "parent": "27b", "select": false}
  },
  "rule": {"panels": {}, "criteria": {}, "rank": []},
  "confirm": {"tests": {}, "locked": {}}
}
```

Полные панели и критерии — в самом файле; они длиннее, чем полезно печатать здесь.

## E.3 Панели, критерии и rank

Панель — это набор reads и метрик, по которым считается сравнение. В раунде 19:

| Панель | Reads | Метрики |
|---|---|---|
| `breadth` | `breadth` | acc, ece |
| `kev` | `transfer`, `hard`, `devtools`, `docs` | acc, ece |
| `short` | `transfer`, `r3test` | acc, brier, confident_error_rate |
| `scienthoon` | `scienthoon` | acc |
| `wanli2` | `wanli2` | acc |
| `pooled_external` | `semif`, `scienthoon`, `wanli2`, `typesafe` | acc |

Критерий — это `left op right`, где `left` — путь вида `panel.metric.candidate|parent|delta|lower|upper`, а `right` — число или другой путь с необязательным `plus`. Примеры из раунда 19:

```json
{
  "1_breadth_lower_above_0": {"left": "breadth.acc.lower", "op": ">", "right": 0},
  "1_kev_lower_at_least_minus_1pp": {"left": "kev.acc.lower", "op": ">=", "right": -0.01},
  "2_unknowable_at_most_0.05": {"left": "unknowable.candidate", "op": "<=", "right": 0.05},
  "3_breadth_ece_at_most_parent_plus_0.01": {
    "left": "breadth.ece.candidate", "op": "<=",
    "right": "breadth.ece.parent", "plus": 0.01
  }
}
```

`lower` и `upper` — границы 95 % интервала парной дельты. Критерии формулируются на границах, а не на среднем: «lower > 0» значит «улучшение доказано», «lower ≥ −1 п.п.» — «ухудшение не больше одного пункта с учётом шума».

`rank` задаёт, как выбрать лучшего среди прошедших. В раунде 19:

```json
"rank": [{"by": ["breadth.acc.delta", "kev.acc.delta"], "order": "desc"}]
```

Это значит: суммировать дельты по breadth и Kev-панели и отсортировать по убыванию. `kev.rounds.rank` берёт только `passed` и только `select`-плечи; атрибуционные в кандидаты не попадают.

## E.4 Bootstrap и served-vs-served

Каждое сравнение — это `kev.rounds.paired`: `paired_bootstrap` на 2 000 ресемплах, seed 0, `aggregation="micro"`. Единица ресемплинга — source-stratified группа `(source, group)`, а не отдельный вопрос: вопросы одного документа и варианты одной записи зависимы.

`paired_bootstrap` требует одинаковый набор чистых пар `(id, question)` у кандидата и родителя. Если один чекпоинт отклонил запись из-за контекста, а другой нет, сравнение не «немного неполное», а невозможное: у вас разные популяции. `drop_ids` в spec существует для известных дублей (devtools-v1); всё остальное должно совпадать.

**Served-vs-served** — второе правило. Каждая сторона служится на температуре, подобранной на своих development-строках. В `kev.rounds.temperature` это `served(rows, [])[0]`. Для SFT-плеч раунда 19 T подбирается на `sft-v1` development, для Kev-27B остаётся shipped 1.38. Если кандидат измерен на T=1.0, а родитель на 1.38, дельта Brier бессмысленна.

`unknowable` — отдельная панель: записи transfer-v9, на которые нет ответа, не подмешиваются в accuracy. `unknowable_report` считает долю уверенных ответов на них; в раунде 19 guard — `≤ 0.05`.

## E.5 Read-out и confirmation

`readout` применяет `rule` ко всем плечам, у которых есть development-строки. Результат — `runs/r<N>-readout/round<N>.json`:

```json
{
  "round": 19,
  "registered": "...",
  "arms": {
    "27b-lr5e6": {"passed": true, "criteria": {...}, "panels": {...}},
    "27b-olddata": {"passed": null, "criteria": {...}}
  },
  "ranking": {"27b": ["27b-lr5e6", "27b-lr2e6"]},
  "candidates": {"27b": "27b-lr5e6"}
}
```

`passed` принимает три значения: `true`, `false` и `null` (reported, не выбирается). `table(report)` печатает по строке на плечо: интервалы, unknowable, вердикт, что именно провалилось.

`confirm --stage <s> --arm <a>` не пересчитывает rule. Он берёт `confirm[s]`, читает указанные панели и пишет `runs/r<N>-verdict/<size>-<s>.json`. В раунде 19 стадии — `tests` и `locked`. Test-стадия: breadth-v1 test lower > 0 и pooled test lower ≥ −1 п.п. Locked: transfer-v4 accuracy ≥ 0.886 (0.896 − 1 п.п.) и served Brier ≤ 0.165.

Ключевое свойство: **read-out не читает test, а confirm не меняет read-out**. Артефакты разделены, поэтому потом можно восстановить, на каких строках принималось решение и не подсматривали ли в test.

## E.6 Архивные раунды

Раунды 5–18 не лежат на main целиком. Их планы, reads и большая часть отчётов — на git-теге `research-archive-2026-09-24`. В spec у них есть `"archive": "research-archive-2026-09-24"`. `validate` в этом случае перечисляет отсутствующее в `archived`, а не в `problems`; `launch`/`watch`/`launch-reads` отказываются перезапускать запись.

```bash
# посмотреть, что из раунда 18 есть в этом checkout
uv run python -m kev.rounds validate experiments/rounds/r18.json

# worktree архива, если нужны строки
git worktree add /tmp/kev-archive research-archive-2026-09-24

# тесты раундов против архива
KEV_ROUNDS_ROOT=/tmp/kev-archive uv run --extra serve python -m pytest tests/test_rounds.py -q
```

Без `KEV_ROUNDS_ROOT` `tests/test_rounds.py` прогоняет только то, что есть на main: read-out раунда 5 и locked verdict раунда 15. Остальные кейсы пропускаются. Это не регрессия, а отсутствие архивных строк.

> **Практика.** Если вы хотите воспроизвести число из старого раунда, не пересчитывайте его вручную. Возьмите spec, укажите `KEV_ROUNDS_ROOT` на worktree архива и запустите `readout`. Тогда вы получите тот же JSON, что и автор, а не новую интерпретацию.

## E.7 Как читать PLAN.md

`PLAN.md` — не блог, а статус-борд. В нём есть:

1. **Where we stand** — текущее состояние и что считается релизом.
2. **What we have learned** — findings 1–13 с evidence. Отрицательные результаты записаны так же подробно, как положительные.
3. **Standing rules** — регистрация, test-once, paired bootstrap, served-vs-served, один кандидат на размер, запрет Jev в обучении.
4. **Round 19** — единственный живой зарегистрированный раунд на main.
5. **Next** — цели и открытые вопросы, которые ещё не стали spec.
6. **Record** — по строке на раунд со ссылкой на verdict.

Читать стоит с конца: `Record` даёт карту, `What we have learned` — что уже проверено, `Round 19` — что происходит сейчас. Числа в `Next` — это планы, а не результаты; не цитируйте их как доказанные.

Отрицательный результат в `PLAN.md` — такой же артефакт, как положительный: что пробовали, какой был критерий, почему не прошло и при какой новой гипотезе стоит вернуться. Если этого нет, следующий читатель повторит тот же запуск и потратит те же GPU-часы.

## E.8 Цикл целиком

```bash
# 1. зарегистрировать: PLAN.md + experiments/rounds/rN.json, закоммитить
# 2. проверить spec и бюджет
uv run python -m kev.rounds validate experiments/rounds/r19.json

# 3. запустить studies (после modal deploy)
uv run python -m kev.rounds launch experiments/rounds/r19.json

# 4. следить, тянуть, читать по одному разу
uv run python -m kev.rounds watch experiments/rounds/r19.json

# 5. read-out
uv run python -m kev.rounds readout experiments/rounds/r19.json

# 6. подтверждение кандидата, по стадиям
uv run python -m kev.rounds confirm experiments/rounds/r19.json --stage tests --arm 27b-lr5e6
uv run python -m kev.rounds confirm experiments/rounds/r19.json --stage locked --arm 27b-lr5e6
```

`watch` опрашивает запущенные trials, тянет завершённые, запускает reads каждого плеча один раз (intent пишется до запуска, лок на плечо), затем пишет read-out. `launch-reads` умеет добить только недостающие reads. `--wait-pid` ставит работу в очередь за другим процессом; `kev.autoresearch session` делает то же под spend cap и никогда не подтверждает.

## E.9 Мини-чеклист читателя

Прежде чем поверить выводу раунда, ответьте на шесть вопросов.

- Могу ли я найти checkpoint, на котором считались числа?
- Могу ли я найти rows/report и воспроизвести сравнение?
- Понимаю ли я, какой split выбирал, а какой читался один раз?
- Есть ли парное сравнение с родителем на тех же строках?
- Был ли test прочитан один раз и только после прохождения правила?
- Следует ли решение из записанного критерия, а не из надежды автора?

Если хотя бы один ответ «нет», перед вами не результат, а черновик. Это не означает, что числа неверны; это означает, что их нельзя цитировать как доказательство.

## Упражнения

1. Откройте `experiments/rounds/r19.json` и выпишите все критерии, которые используют `lower`/`upper`. Сколько из них — primary, сколько guard, сколько calibration?
2. Запустите `validate` на `r19.json` и на `r18.json`. Чем отличается вывод `problems` от `archived`? Почему launch ведёт себя по-разному?
3. Возьмите один read-out и пересчитайте `paired` для accuracy вручную на 5 строках. Совпадает ли направление дельты с JSON?
4. Прочитайте finding 12 в PLAN.md. Придумайте guard, который на панели из 89 строк не может сработать, и переформулируйте его на пуле.
5. Найдите в `r19.json` атрибуционное плечо. Почему оно `select: false` и что оно измеряет?
6. Сравните `readout` и `confirm` в `kev/rounds.py`. Что каждый читает и что пишет? Почему verdict не входит в read-out?
7. Поднимите worktree архива и прогоните `tests/test_rounds.py` с `KEV_ROUNDS_ROOT`. Какие тесты выполнились, какие skip?
