# Rounds и PLAN: как читать исследование

Kev использует rounds/experiments как дисциплину воспроизводимости. Это не бюрократия ради бюрократии: цель — не перепутать исследование, селекцию и финальный отчёт.

## E.1 Что такое round

Round — зарегистрированный экспериментальный пакет. До обучения/чтения фиксируются:

- гипотеза и критерий успеха;
- arms (кандидаты) и parents;
- suites/splits для readout;
- правила отбора;
- budget/ресурсы.

В репозитории specs лежат в `experiments/rounds/` (а архивные планы — в `research-archive-*` тегах по политике проекта).

## E.2 Артефакты

| Артефакт | Роль |
|---|---|
| `rN.json` | спецификация round |
| `runs/*` | сырые run/checkpoint/report |
| `runs/rN-readout/roundN.json` | агрегированный readout |
| `runs/rN-verdict/*` | решение по правилу |
| `PLAN.md` | человеческое резюме, next steps, negative results |

## E.3 Как читать PLAN

Смотрите порядок:
1. цель/гипотеза;
2. что запускалось (exact arms);
3. evidence (пути к report/rows);
4. вывод (win/loss/noise);
5. что делать дальше.

Красные флаги:
- нет путей к артефактам;
- числа без split/checkpoint;
- вывод сильнее evidence.

## E.4 Правила чтения

- **Development** выбирает.
- **Test** читается один раз финальным кандидатом.
- Locked/private suites не обходить.
- Eval-only данные не использовать в train.

Это защищает от случайной "победы", полученной повторным взглядом на test.

## E.5 Paired compare

Для двух моделей сравниваются одинаковые строки. Разница считается по paired bootstrap:

```bash
uv run python -m kev.compare --candidate runs/A --reference runs/B --bootstrap 2000
```

Интерпретируйте интервал разницы, а не только среднюю.

## E.6 Negative results

Если гипотеза не сработала, это фиксируется:
- что пробовали;
- какой был критерий;
- почему не прошло;
- почему не стоит повторять без нового основания.

Это экономит деньги и GPU.

## E.7 Воспроизведение

Обычно путь такой:

```bash
uv run python -m kev.rounds validate <spec>
uv run python -m kev.rounds readout <spec>
```

(Конкретные команды зависят от round и наличия артефактов; см. `python -m kev.rounds --help` и `docs/autoresearch.md`.)

## E.8 Мини-чеклист читателя

- Могу ли я найти checkpoint?
- Могу ли я найти rows/report?
- Понимаю ли я split?
- Есть ли compare с baseline?
- Был ли test прочитан один раз?
- Решение следует из правила, а не из надежды?
