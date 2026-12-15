# Запуск эксперимента 04_roi

## 1. Быстрые проверки — Windows

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
python -m compileall -q core tools
python tools/check_roi.py
python tools/apply_roi.py --help
```

## 2. Необязательная настройка на validation

Сначала получите предсказания validation той же моделью. Параметры проверяются на них, а не на test. Для устойчивой ROI стационарных сцен:

```bash
python3 tools/build_static_rails_roi.py --predictions /path/to/validation_predictions.jsonl --output configs/roi_static_regions.json --split-name validation --rail-confidence 0.25
```

## 3. Передача кода — Windows

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\upload_roi_code.ps1
```

## 4. Расчёт трёх вариантов и метрик — RK3588

Повторного инференса нет: используются `results/03_quantization/int8/benchmark/predictions.jsonl`. Выполнять в `tmux` или через `nohup`:

```bash
cd /home/pi/rk3588_yolov8s_research
nohup bash scripts/run_roi_quality.sh > logs/roi_driver.log 2>&1 &
tail -f logs/roi_driver.log
```

После строки `ROI QUALITY COMPLETE`:

```bash
bash scripts/build_roi_visuals.sh
```

## 5. Получение результатов — Windows

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch_roi_results.ps1
```

Импортируйте компактные результаты и сформируйте архив:

```powershell
python tools/import_roi_result.py --source .\results\board_roi_copy --root .
python tools/build_roi_archive.py --root .
```

Скрипты не перезаписывают завершённые результаты. Неполные каталоги сохраняются для диагностики и требуют нового каталога либо осознанного ручного решения.
