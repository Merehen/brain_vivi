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
- `patches/` — применённые патчи стенда (0001, 0002) с описанием и протоколом проверки
- `reports/` — отчёты прогонов и `test.lock`
- `legacy/` — прежний код ViVi Brain (граф + SQLite), только для справки

## Запуск стенда

```bash
python3 -m stand.run --phase dev --systems gmm_bic,kmeans_sil,vivi.concepts:run_stream
python3 -m stand.run --phase test --partial --systems vivi.concepts:run_stream   # один раз
python3 -m stand.run --phase dev_v2 --systems gmm_bic,gmm_tied_bic,gmm_full_bic,gmm_spherical_bic,kmeans_sil,single,vivi.concepts:run_stream
python3 -m stand.run --phase test_v2 --partial --systems gmm_bic,gmm_tied_bic,gmm_full_bic,gmm_spherical_bic,kmeans_sil,single,vivi.concepts:run_stream
python3 -m stand.sensitivity --seeds 6
python3 -m stand.scale_bench --repeat 3
```

- Замок `reports/test.lock` включает код всего пакета каждой прогоняемой
  системы, а не только код стенда: смена движка после открытия test — отказ.
  Контрольная сверка выполняется и в конце прогона (патчи 0001 + 0002,
  описание — `patches/README_PATCH.md`).
- `--partial` (только test): контрольная точка после каждого зерна,
  прерванный прогон продолжается повторным запуском той же команды.
  Продолжение доделывает ровно недостающие индексы зёрен, итог не зависит
  от порядка завершения воркеров и воспроизводим байт-в-байт.
- Прежний test (19.12, движок v3) закрыт как исторический, его артефакты
  из `reports/` удалены (замок снят). Новый test v2 открывается после
  расширения стенда — причины и порядок в `docs/DECISIONS.md` и Issue #3.

Требования: Python 3.10+, numpy, scipy, scikit-learn.
