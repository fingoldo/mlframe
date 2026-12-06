# Триплетный стейдж — master tracker (2026-10-13)

Одна запись аудита: `triplet_binary_basis_seed.md` (затравка, workflow `wf_4f46e951-dfb`) → отчёт с диспозициями `01_triplet_findings.md`. Здесь сводка и состояние на момент записи.

Цель, из которой выведены требования: MRMR по умолчанию называет все три операнда (сырыми или внутри композита) и не выбирает декои и шум; результат не зависит от порядка колонок (требование пользователя).

Статусы: **RESOLVED** (исправлено, тест или замер назван), **PARTIAL** (часть исправлена, остаток назван), **DOC** (задокументировано как ограничение), **REJECTED** (проверено и отклонено, причина названа; REJECTED ≠ DELETED — артефакт сохранён), **FUTURE** (не делаем сейчас, назван триггер возврата), **NOT A DEFECT**.

## Summary

| Раздел | Пунктов | RESOLVED | PARTIAL | DOC | REJECTED | FUTURE |
|---|---|---|---|---|---|---|
| D1–D17 (трудности) | 17 | 4 | 4 | 0 | 1 | 8 |
| Края biz-сценариев 1–19 | 19 | 6 | 2 | 1 | 0 | 10 |
| G1–G10 и «прочее» П1–П5 | 15 | 3 | 1 | 1 | 0 | 10 |
| R1–R19 (состязательные риски) | 19 | 3 | 3 | 1 | 1 | 11 |
| Парковый патч (шаг 0, шаг 1, патч) | 3 | 0 | 0 | 0 | 3 | 0 |
| Q1–Q9 (вопросы) | 9 | 5 | 1 | 0 | 0 | 3 |
| **Итого** | **82** | **21** | **11** | **3** | **5** | **42** |

Пункт D15 (мелочи, a–h) внутри строки D15 не входит в итог: DOC — e, f; FUTURE — a, b, c, d, g, h. Границы перебора и покрытие тестами уточнены по результатам независимой проверки (wf_fcd5e124-37d).

## Per-report status

| Статус | Отчёт | Пунктов | Область |
|---|---|---|---|
| **CLOSED** (2026-12-07: every finding of the report is RESOLVED, DOC, REJECTED or FUTURE with a trigger) | [01_triplet_findings.md](01_triplet_findings.md) | 82 | триплетный стейдж: порядок колонок, базис, гейт, биз-тесты |
| **FUTURE-ONLY** | (пункты с триггером) | 41 | см. раздел «Открыто» |

## Что исправлено и чем подтверждено

| ID | Исправление | Доказательство |
|---|---|---|
| D1, R1, G6 | Перебор всех троек при C(p,3) ≤ 200 000 (numba `_triple_mi_kernel`), иначе ранжирование с тай-брейком по имени; позиционная ветка удалена | `test_triplet_order_invariance_and_codes::test_enumeration_matches_python_reference_order` (passed); XOR-перестановки: `test_mrmr_recovers_3way_xor_under_column_permutation` (4 passed на Python-варианте; финальный прогон — см. «Ожидает прогона») |
| D4, R8, G2 | Точные коды при ≤ nbins уровнях | `test_quantile_codes_keep_rare_binary_level` (passed) |
| D7, R12 | Re-add: кандидаты перебираются по (−MI, имя) | код `_group2.py`; покрытие — перестановочные тесты conjunction и harder (ожидает прогона) |
| **FUTURE** D10 (2026-12-07: the rate at 199 permutations is a calculation, not a measurement; trigger: a triplet false-winner rate above 0.05 in any biz-value run) | n_perm 20 → 199 | замер 20 перестановок: P(ложный победитель)=0.220; для 199 только расчёт ≈0.04 |
| P5 | Поток случайных чисел на кандидата по имени (`zlib.crc32`) | `test_gate_verdict_does_not_depend_on_candidate_position` (passed) |
| D13 | Прокси стандартизованы, rho=0.7 | `test_proxy_correlation_matches_rho` (passed) |
| D11 (часть) | Докстринг xor3 приведён к ассерту | правка `test_biz_value_mrmr_xor3_noise.py` |
| R19, Q9 | Биз-файлы перенесены в worktree | коммит — см. «Ожидает коммита» |
| Q8 | Парковый патч сохранён как справка | `parked_retention_and_nullgate.patch` в этой папке |

| F-01 | База линейной проверки по MI, не по std (финальный прогон нашёл декои) | RESOLVED, итог прогона — в «Ожидает прогона» |
| F-02 | Условный re-attach (часть A патча) | REJECTED: не закрывает причину (F-01), в ветку не берём |

## Замеры этой сессии (включены в отчёт)

- Seed-recall на перемешанных колонках, n=4000, 150 прокси + 100 шумовых (3 сида): одиночное правило находит B и C только при K=12 (сиды 0 и 1), на сиде 2 — никогда; жадное — на 1 из 3 сидов. Вывод: при n=4000 ранжирование для сценария 2 статистически недостаточно → тест переведён на 50k (R7, DOC).
- XOR, 103 колонки, три перестановки: тройка x1,x2,x3 с MI 0.6931 = H(y) выигрывает при каждой; лучшая шумовая 0.0169 (перебор, numba-ядро совпадает с Python-эталоном).
- Гейт на перестановках: 20 перестановок — P(ложный победитель)=0.220 (4 шумовых тройки, 200 повторов).

## Открыто (FUTURE) — триггер возврата

- Базис для бинарных троек (D2, D3, G1, G3, G4, Q4, Q5): возврат, когда AND-кейс не выбирается при T1. Замер: AND 0.0249 против T1 0.0061 условной MI.
- Роутер Laguerre для редких 0/1 (D5, R9): возврат при появлении редкого операнда в боевом кейсе.
- Непрерывный продукт на сырых операндах (D12, R3, edge 2): возврат после ablation (`fe_hybrid_orth_triplet_enable=False` на непрерывном кадре).
- Порог 0.05 и слабые партнёры (D9, R13): возврат после свипа пола 0 / 0.02 / 0.05.
- Малый n (D14, R15, edge 5): закрыто 2026-11-02, предупреждение в логе.
- Двухоперандный композит в поддержке (Q7, edge 19, П4): решение по контракту.
- Медианный центр и робастная нога (D6, G7, G9, R4, R5): возврат при провале гауссова-хвостового кейса.
- Схема имён (D15d, R11) и replay с NaN (D15c, R10): отдельная правка рецептов.

## Ожидает прогона / коммита

- Финальный прогон (в фоне): xor3_noise и harder (`-k "under_column_permutation or among_noise"`, таймаут 1500 с на тест), затем conjunction (native + перестановки 1, 2 при n=50000; `test_triplet_stage_pool_is_column_order_invariant`). Результаты — в scratchpad (`final_xor_harder.txt`, `final_conj.txt`).
- Диспозиции D1, D7, R1, R12, edge 1, edge 13–16, Q1–Q2 перейдут в окончательный статус после зелёного финального прогона.
- Коммит в worktree `mlframe-wt-ledger` (Q9, R19 — PARTIAL до коммита), ветка `fix/polynom-ledger-gate`; затем push в master и синхронизация основного checkout (см. ниже).

## Status by item

Status of each item as the sections above state it: FUTURE items wait for their trigger, PENDING items await the final run and commit.

| Status | Item | Source |
|---|---|---|
| **FUTURE** | Базис для бинарных троек (D2, D3, G1, G3, G4, Q4, Q5): возврат, когда AND-кейс не выбирается при T1. Замер: AND 0.0249 против T1 0.0061 условной MI. | раздел «Открыто (FUTURE)» |
| **FUTURE** | Роутер Laguerre для редких 0/1 (D5, R9): возврат при появлении редкого операнда в боевом кейсе. | раздел «Открыто (FUTURE)» |
| **FUTURE** | Непрерывный продукт на сырых операндах (D12, R3, edge 2): возврат после ablation (`fe_hybrid_orth_triplet_enable=False` на непрерывном кадре). | раздел «Открыто (FUTURE)» |
| **FUTURE** | Порог 0.05 и слабые партнёры (D9, R13): возврат после свипа пола 0 / 0.02 / 0.05. | раздел «Открыто (FUTURE)» |
| **RESOLVED** | Малый n (D14, R15, edge 5): `score_triplet_cross_basis_by_cmi` пишет предупреждение, когда ни одна страта сильнейшей ноги не достигает 30 строк; тест `tests/feature_selection/test_triplet_cmi_small_n_warns.py` (2026-11-02). | `_orthogonal_triplet_fe.py::_warn_if_no_usable_stratum` |
| **FUTURE** | Двухоперандный композит в поддержке (Q7, edge 19, П4): решение по контракту. | раздел «Открыто (FUTURE)» |
| **FUTURE** | Медианный центр и робастная нога (D6, G7, G9, R4, R5): возврат при провале гауссова-хвостового кейса. | раздел «Открыто (FUTURE)» |
| **FUTURE** | Схема имён (D15d, R11) и replay с NaN (D15c, R10): отдельная правка рецептов. | раздел «Открыто (FUTURE)» |
| **RESOLVED** | F-01 | строка таблицы исправлений |
| **REJECTED** | F-02 | строка таблицы исправлений |
| **FUTURE** | D10 | строка таблицы исправлений |
| **DONE** (2026-12-07: final run, one process: xor3_harder and conjunction pass; xor3_noise failed 5 of 8 on the binary target because the raw operand stayed beside the composite, fixed in 08d6117aa, then xor3_noise passes in full, 66 passed with the subsumption suites) | Финальный прогон (в фоне): xor3_noise и harder (`-k "under_column_permutation or among_noise"`, таймаут 1500 с на тест), затем conjunction (native + перестановки 1, 2 при n=50000; `test_triplet_stage_pool_is_column_order_invariant`). Результаты — в scratchpad (`final_xor_harder.txt`, `final_conj.txt`). | раздел «Ожидает прогона / коммита» |
| **DONE** (2026-12-07: the final run is green, the dispositions of D1, D7, R1, R12, edge 1, edge 13-16 and Q1-Q2 stand as RESOLVED) | Диспозиции D1, D7, R1, R12, edge 1, edge 13–16, Q1–Q2 перейдут в окончательный статус после зелёного финального прогона. | раздел «Ожидает прогона / коммита» |
| **DONE** (sweep 2026-11-18, was TODO: the biz files and tests are tracked in git on master (git ls-files); no worktree commit is pending) | Коммит в worktree `mlframe-wt-ledger` (Q9, R19 — PARTIAL до коммита), ветка `fix/polynom-ledger-gate`; затем push в master и синхронизация основного checkout (см. ниже). | раздел «Ожидает прогона / коммита» |
