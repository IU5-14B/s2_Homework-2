# Demonstration plots

Эта папка содержит проверочные визуализации для текущего проекта обработки изображения `0006pic001.jpg`.

Запуск из корня проекта:

```bash
python3 "demonstration plots/make_demonstration_plots.py"
```

Скрипт читает:

- `results/debug/first_graph_points.csv`
- `results/debug/second_graph_points.csv`
- `results/first_graph.png`
- `results/second_graph.png`
- `results/result.csv`

И создает:

- `first_trace_from_coordinates.png` и `second_trace_from_coordinates.png` - линии, восстановленные только из координат `x_px,y_px`;
- `first_trace_overlay.png` и `second_trace_overlay.png` - те же координаты, наложенные поверх выделенных графиков;
- `calibrated_timeseries.png` - оба временных ряда после калибровки;
- `demonstration_summary.png` - сводная картинка для быстрой визуальной проверки.

Во втором графике исходные CSV-точки хранятся в общей системе координат всего изображения. Для панельных визуализаций скрипт автоматически вычитает высоту первого графика.
