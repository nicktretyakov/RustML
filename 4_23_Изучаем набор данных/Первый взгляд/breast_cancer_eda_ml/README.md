# breast_cancer_eda_ml
Сначала изучи load_breast_cancer, до того как какая-либо модель начнёт на нём обучаться. Стартовый код загружает его в df и считывает имя признака. Выведи:

    Размер и количество пропущенных ячеек.
    Минимум, максимум и медиану признака из describe().
    Долю каждого класса в целых процентах, в порядке классов.
    Базовый уровень: наибольшую долю и соответствующий класс.

Для цветов ириса и входных данных petal length (cm) вывод будет таким:

Size: 150 samples, 4 features
Missing cells: 0
petal length (cm): 1.0 to 6.9, median 4.35
setosa: 33%
versicolor: 33%
virginica: 33%
Baseline: 33% by always answering setosa
Программа на Rust для разведочного анализа (EDA) набора данных `load_breast_cancer` перед обучением ML-моделей.

## Сборка и запуск

```bash
echo "mean radius" | cargo run --release --quiet
```

## Запуск модульных тестов

```bash
cargo test
```
