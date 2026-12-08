# Washing Machines Feature Comparison (Rust + ML + SOLID)
Магазин сравнивает стиральные машины по цене ($), энергопотреблению (kWh в год) и расходу воды (литров за стирку); эти характеристики указаны в features. Программа считывает позиции двух машин — i и j. Выведите:

    Squared gaps: разницу по каждой характеристике, возведённую в квадрат.
    Distance: расстояние, округлённое до 2 знаков после запятой.
    Dominant feature: название характеристики с наибольшей разницей в квадрате.

Для двух других машин:

Squared gaps: [2500 6400    1]
Distance: 94.35
Dominant feature: energy
Проект сравнения характеристик стиральных машин (`price`, `energy`, `water`) на Rust.

## Архитектура
- **Макросы**: `define_appliance_matrix!` для инициализации матрицы признаков и `format_numpy_array!` для вывода в стиле NumPy.
- **ООП и SOLID**: разделение ответственности между `ApplianceCatalog`, `MlMetricEngine`, `ParallelEuclideanComparator`, `ReportPresenter` и `ComparisonPipeline` через типажи `CatalogProvider` и `PairwiseComparator`.
- **Многопоточность**: параллельный расчёт квадратов разностей и суммирование с использованием `rayon`.
- **Машинное обучение**: индексация объектов с помощью `KdTree` и расчёт метрики `L2Dist` из крейта `linfa-nn`.

## Сборка и запуск
```bash
cargo test
cargo run --release
```
