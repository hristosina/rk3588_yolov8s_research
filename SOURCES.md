# Источники

- Rockchip, RKNN-Toolkit2, версия 2.5.0, commit `2c723177a94fac65cbc036d722907ddbc91980cf`: https://github.com/airockchip/rknn-toolkit2 — преобразование и сведения о runtime.
- Rockchip, RKNN Model Zoo, commit `837db8e992815ff8647eadb709f07067f4bc3a71`: https://github.com/airockchip/rknn_model_zoo — конвертер, запуск и постобработка YOLO на RK3588.
- Rockchip fork Ultralytics YOLOv8, commit `4674fe6e003dfbc5f2250d3b39dd31faaf7a9877`: https://github.com/airockchip/ultralytics_yolov8 — экспорт обученных весов в статический ONNX.
- Ultralytics, Export mode: https://docs.ultralytics.com/modes/export/ — параметры экспорта YOLO в ONNX.
- Ultralytics, исходный код YOLOv8: https://github.com/ultralytics/ultralytics — структура выходов и DFL.
- COCO API: https://github.com/cocodataset/cocoapi — единая реализация COCOeval и PR-кривых.
- Репозиторий портирования проекта: https://github.com/hristosina/rk3588_model_preparing — зафиксированный процесс подготовки RKNN.
- Локальный `rk3588/rknn-benchmark` — исходная реализация сравнительного теста пяти детекторов; переиспользованы runtime, letterbox, DFL и формат результатов.

## Предварительная обработка

- He, K.; Sun, J.; Tang, X. “Single Image Haze Removal Using Dark Channel Prior”, CVPR 2009, DOI `10.1109/CVPR.2009.5206515`: https://people.csail.mit.edu/kaiming/publications/cvpr09.pdf — физическая модель дымки, dark channel, оценка атмосферного света и transmission.
- He, K.; Sun, J.; Tang, X. “Guided Image Filtering”, ECCV 2010, DOI `10.1007/978-3-642-15549-9_1`: https://kaiminghe.github.io/publications/eccv10guidedfilter.pdf — линейное по числу пикселей уточнение transmission с сохранением границ.
- Zuiderveld, K. “Contrast Limited Adaptive Histogram Equalization”, Graphics Gems IV, 1994, pp. 474–485: https://gameenginegems.com/gemsdb/article.php?id=970 — исходный метод CLAHE.
- OpenCV 4.x, `cv::CLAHE`: https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html — используемые параметры `clipLimit`, `tileGridSize` и операция `apply`.
- OpenCV 4.x, miscellaneous image transformations (`cv::LUT`): https://docs.opencv.org/4.x/d2/de8/group__core__array.html — табличная реализация степенного преобразования uint8.

Перед публикацией следует фиксировать фактическую версию `librknnrt.so` из манифеста каждого прогона.

## Посттренировочное квантование

- Rockchip, RKNN-Toolkit2 2.5.0: https://github.com/airockchip/rknn-toolkit2 — API `config`, `build`, типы тензоров и runtime; используется строго версия 2.5.0.
- Rockchip, RKNN Model Zoo, YOLOv8 converter: https://github.com/airockchip/rknn_model_zoo/blob/main/examples/yolov8/python/convert.py — официальные `mean_values=[[0,0,0]]`, `std_values=[[255,255,255]]`, `do_quantization` и dataset.txt.
- Rockchip, RKNN Model Zoo README: https://github.com/airockchip/rknn_model_zoo/blob/main/README.md — официально заявленная поддержка FP16/INT8 YOLOv8 на RK3588.
- Rockchip, RKNPU2 User Guide, quantization configuration: https://lo01.g77k.com/aeb/docs/en/Common/NPU/rknpu2/02_Rockchip_RKNPU_User_Guide_RKNN_SDK_V2.0.0beta0_EN.pdf — `asymmetric_quantized-8`, алгоритмы normal/KL/MMSE, channel/layer и формат calibration dataset. Используется для определения терминов; фактический API проверяется на Toolkit2 2.5.0.
- OpenCV, image hashing concepts: https://docs.opencv.org/4.x/d4/d93/group__img__hash.html — основание для удаления почти одинаковых кадров; в скрипте реализован простой воспроизводимый 64-bit dHash без зависимости `opencv-contrib`.

## Пространственная взаимосвязь train–rails

- Divvala, S. K.; Hoiem, D.; Hays, J. H.; Efros, A. A.; Hebert, M. “An Empirical Study of Context in Object Detection”, CVPR 2009: https://www.cs.cmu.edu/~dhoiem/publications/context_cvpr09.pdf — обоснование использования объектного и пространственного контекста для уточнения результатов детектирования.
- Mottaghi, R. et al. “The Role of Context for Object Detection and Semantic Segmentation in the Wild”, CVPR 2014: https://openaccess.thecvf.com/content_cvpr_2014/html/Mottaghi_The_Role_of_2014_CVPR_paper.html — влияние отношений между объектами и сценой на распознавание; используется как методологическое основание, а не как готовая реализация.
- COCO API, `COCOeval`: https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py — порядок confidence, IoU-сопоставление, PR-массивы и параметр `maxDets`; во всех вариантах сохранено `maxDets=300`.
- Python `fnmatch`: https://docs.python.org/3/library/fnmatch.html — сопоставление имени кадра с заранее сохранённой областью стационарной видеосцены.
- Ultralytics, YOLO Object Detection Dataset Format: https://docs.ultralytics.com/datasets/detect/ — формат строки `class x_center y_center width height`, нормализованные координаты 0–1; используется для чтения покадровых GT-рамок rails в диагностическом эксперименте.

GT ROI не заимствует отдельный алгоритм из внешнего источника: он повторно использует зафиксированный критерий Dynamic ROI и меняет только источник рамок rails. COCOeval и пространственный контекст описаны источниками выше.
