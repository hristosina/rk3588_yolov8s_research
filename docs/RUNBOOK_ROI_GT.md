# Запуск диагностического GT ROI

Повторный инференс не выполняется. Используются сохранённые INT8-предсказания и существующие YOLO-labels теста. Все 6439 кадров остаются в оценке.

## 1. Быстрые проверки и передача — Windows

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
python -m compileall -q core tools
python tools/check_roi.py
python tools/apply_roi.py --help
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\upload_roi_gt_code.ps1
```

## 2. Smoke на 20 сохранённых предсказаниях — RK3588

```bash
cd /home/pi/rk3588_yolov8s_research
rm -rf /tmp/roi_gt_smoke
.venv/bin/python tools/apply_roi.py \
  --input results/03_quantization/int8/benchmark/predictions.jsonl \
  --config configs/roi_train_gt.json \
  --dataset /home/pi/rknn-benchmark/dataset/test_scenarios \
  --mode hard --limit 20 --output /tmp/roi_gt_smoke
wc -l /tmp/roi_gt_smoke/predictions.jsonl /tmp/roi_gt_smoke/decisions.jsonl
```

Ожидается по 20 строк, `rail_source: ground_truth`, отсутствие traceback. Временный каталог не относится к итоговым результатам.

## 3. Полный пересчёт качества без инференса — RK3588

```bash
cd /home/pi/rk3588_yolov8s_research
nohup bash scripts/run_roi_gt_quality.sh > logs/roi_gt_driver.log 2>&1 &
echo $!
tail -f logs/roi_gt_driver.log
```

Завершение отмечается строкой `ROI GT DIAGNOSTIC COMPLETE`. При повторном запуске завершённые режимы пропускаются; частичный каталог не перезаписывается.

## 4. Сравнительные изображения и архив — RK3588

```bash
cd /home/pi/rk3588_yolov8s_research
bash scripts/build_roi_gt_visuals.sh
.venv/bin/python tools/build_roi_gt_archive.py --root .
```

Архив диагностического эксперимента называется `06_ROI_GT_THESIS_DATA.zip`.

## 5. Получение результатов — Windows

```powershell
cd D:\study\diplom\rk3588_yolov8s_research
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\fetch_roi_gt_results.ps1
```

Скрипт создаёт новый каталог `results\board_roi_gt_copy`; существующий каталог не перезаписывается.
