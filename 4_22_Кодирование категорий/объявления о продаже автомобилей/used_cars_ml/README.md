# used_cars_ml
Сайт подержанных автомобилей подготавливает объявления для модели цены. В listings.csv есть столбцы fuel, condition (fair, good, excellent), km и price. Программа считывает значение fuel.

    Добавьте condition_score: fair — 1, good — 2, excellent — 3.
    Добавьте mileage: low — до 50000 км, mid — до 120000, high — до 300000.
    Выполните one-hot-кодирование fuel в cars (dtype=int).
    Выведите форму таблицы, количество автомобилей в каждом диапазоне пробега, а также количество записей с выбранным значением fuel, среднюю цену и среднее значение состояния (2 знака после запятой).

Пять других объявлений преобразуются в такую таблицу:

При вводе hybrid программа выводит:

Shape: (5, 8)
mileage
low     1
mid     3
high    1
Name: count, dtype: int64
hybrid listings: 3
Mean price: 10500.0
Mean condition: 2.0
Rust-реализация пайплайна подготовки данных и обучения модели линейной регрессии (`linfa-linear`) для оценки стоимости подержанных автомобилей.

## Структура проекта
- `Cargo.toml` — зависимости (`csv`, `serde`, `rayon`, `ndarray`, `linfa`, `linfa-linear`, `thiserror`)
- `src/main.rs` — реализация с применением SOLID, макросов, многопоточности и юнит-тестов
- `listings.csv` — тестовый набор данных

## Запуск и тестирование

```bash
# Запуск с передачей типа топлива в stdin
echo "hybrid" | cargo run --release

# Запуск юнит-тестов
cargo test
```
