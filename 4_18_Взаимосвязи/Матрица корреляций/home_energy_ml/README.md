# home_energy_ml
Энергетическая компания провела опрос среди 24 домов зимой. В homes.csv есть код home и числовые столбцы area_m2, insulation_cm, residents, outside_temp_c и heating_kwh. Программа считывает целевой столбец.

    Выведи столбец целевой переменной из матрицы корреляции, округлив значения до 2 знаков после запятой.
    Выведи Strongest:, название другого столбца, наиболее сильно связанного с целевым, и его r, как показано ниже.

Для другого опроса и целевого столбца heating_kwh:

windows        0.72
floors         0.68
age_years      0.23
heating_kwh    1.00
Name: heating_kwh, dtype: float64
Strongest: windows (r = 0.72)
Проект на Rust для корреляционного анализа данных опроса 24 домов (`homes.csv`) в формате `pandas` с использованием ООП, SOLID, многопоточности (`rayon`), декларативных макросов (`macro_rules!`) и машинного обучения (`linfa`).

## Запуск

```bash
echo "heating_kwh" | cargo run --quiet
```
