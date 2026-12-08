# Strawberry Watering ML & Permutation Test (Rust)
На ферме поливают клубнику утром или вечером. Стартовый код разделяет strawberries.csv на morning и evening, перечисляет columns, считывает level и определяет shuffled_diffs.

    Для каждого столбца вычисли фактическую разницу (среднее за вечер минус среднее за утро), перемешанные разницы (сначала утро) и p-значение.
    Выведи строку для каждого столбца, как показано ниже (разница — 2 знака после запятой, p — 3): differs, если p меньше level.
    Посчитай количество столбцов, в которых есть различие.

Другая ферма, уровень 0.05:

berries: difference -5.4, p = 0.009, differs
weight_g: difference 0.2, p = 1.0, could be chance
sweetness_brix: difference 0.46, p = 0.022, differs
leaf_spots: difference 0.6, p = 0.397, could be chance
Columns that differ: 2 of 4
Проект выполняет многопоточный перестановочный тест и обучение ML-классификатора (`linfa-logistic`) для сравнения утреннего (`morning`) и вечернего (`evening`) полива клубники по данным `strawberries.csv`.

## Запуск проекта
```bash
echo "0.05" | cargo run --release
```

## Запуск модульных тестов
```bash
cargo test
```
