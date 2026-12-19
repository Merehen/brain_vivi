# brain_vivi

Цифровой мозг VIVI: модульная система, которая учится как ребёнок, не врёт,
работает на слабом железе (CPU, без GPU) и выполняет задачи как сотрудник.

Цель ближайшего этапа: **минимальная рабочая версия (MVP)** — см. `docs/ROADMAP.md`.

Перенесено из `Merehen/vivi-brain` (ветка `foundation`).

## Структура

- `docs/PRINCIPLES.md` — правила разработки и приёмки (обязательны)
- `docs/ROADMAP.md` — этапы и критерии «готово»
- `docs/DECISIONS.md` — журнал решений и результатов проверок
- `stand/` — стенд приёмки понятий (миры, метрики, baseline, замок test)
- `vivi/` — движок понятий (этап 1)
- `configs/worlds.json` — параметры dev/test миров
- `reports/` — отчёты прогонов и `test.lock`
- `legacy/` — прежний код ViVi Brain (граф + SQLite), только для справки

## Запуск стенда

```bash
python3 -m stand.run --phase dev --systems gmm_bic,kmeans_sil,vivi.concepts:run_stream
python3 -m stand.run --phase test --systems vivi.concepts:run_stream   # один раз
```

Требования: Python 3.10+, numpy, scipy, scikit-learn.
