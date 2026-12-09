# Avito ML Cup 2026 — Чистый ансамбль и проект (`0.3993262605208566` Public LB)

Этот архив содержит структуру ансамбля, обученные компоненты моделей, их манифесты/отчёты и исходный код для воспроизведения чистого решения (`100%` собственная разработка, `0%` внешних пакетов). Готовый `.parquet` сабмита в архив не включён и при необходимости собирается скриптом `code/reproduce_flagship.py`.

## Архитектура ансамбля (4 уровня, `0%` внешних пакетов)
1. **Stage-1 (нейросетевые и базовые модели на кликах train, 0 меток Val):**
   - Опорные модели `M1v3`, `M2CFv3`, `V4v3`, ранние доноры `M1ep1`, `M2ep2`, `SG1film`, а также `N67` и `Gen2_S19`.
2. **Stage-2 (`Gen 3 CLEAN`, 5-фолдовый OOF + FullRefit без дрейфующих `v4p_*` / `tier1_louz`):**
   - `models/Gen3_CLEAN_s21/`: `s21_titan_allsight.py`
   - `models/Gen3_CLEAN_s23_k48/`: `s23_topk_pairwise_reranker.py`
   - `models/Gen3_CLEAN_s20/`: `s20_looped_mhc_moe_ranker.py`
   - `models/orth7_sealed/`: 7-слотовый снимок `Orth7` (`N67 0.27`, `Gen2_S19 0.30`, `S21_blend 0.11`, `S23v2 0.09`, `S20v2 0.08`, `ValFT3 0.12`, `V4ep1 0.03`).
3. **Val-FT (5-фолдовое дообучение Stage-1 нейросетей на Val, строго user-disjoint, пофолдовый `feed_z`):**
   - `models/M2CFv3_ValFT_3seed/`: 3-сидовый Val-FT от `M2-CF-v3` (слот `V4ep1`, 100%)
   - `models/M1v3_ValFT_2seed/`: 2-сидовый Val-FT от `M1-v3` (`pl_weight = 0.0`, слот `ValFT3`, 50%)
4. **Level-3 (`fixed_swap` + `LenTemp beta = 0.30`, 0 степеней свободы):**
   - Фиксированные температуры слотов (`S21 T=0.45`, `S23 50% T=0.45`, `S20 50% T=0.55`, `M2CF3 T=0.50`, `M1_2s 50% T=0.45`) и масштабирование температуры по длине ленты `LenTemp (beta = 0.30)`.

## Метрики и воспроизводимость
- **5-фолдовая Val (user-disjoint):** `M_len = 0.397860`, `A_disjoint = 0.404696`, `Oracle_B = 0.404304`, `D2xB = 0.402452`, `LU50 = 0.353927`, `short20 = 0.608717`, `unseen = 0.406466`.
- **Public LB:** `0.3993262605208566`.
- **Команда воспроизведения (из корня распакованного архива):**
  ```bash
  python code/reproduce_flagship.py --export-parquet out_flagship.parquet --sample-submission path/to/sample_submission.parquet
  ```
  При передаче оригинального `sample_submission.parquet` формирует файл с `SHA-256 = 33be9a1826cf3c869392568d42c556460fddccb322802be9a4758715e38791c6`.
