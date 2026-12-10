# breast_cancer_corr_ml
Какие характеристики ткани модели следует проверить в первую очередь? Входные данные — группа, error или worst, и k; в стартовом коде признаки группы помещены в X.

    Ранжируй признаки по силе их связи r с y.
    Выведи топ k признаков с их знаковыми значениями r, округлёнными до 2 знаков после запятой.
    Проверь знак: выведи средние значения самого сильного признака по классам.

Для группы mean и k = 2:

Top 2 mean features:
mean concave points: -0.78
mean perimeter: -0.74
mean concave points by class: malignant 0.09, benign 0.03
Программа на Rust для ранжирования признаков ткани (группы `mean`, `error`, `worst`) по силе линейной корреляции Пирсона `|r|` с целевой переменной и вывода средних значений самого сильного признака по классам (`malignant` и `benign`).

## Архитектура
- **ООП и SOLID**: разделение ответственности между загрузчиком данных (`WisconsinCancerRepository`), многопоточным вычислителем корреляций (`ParallelPearsonEngine`), ML-валидатором (`LinfaFeatureScalerValidator`) и сервисом (`FeatureRankingService`).
- **Машинное обучение**: `linfa`, `linfa-preprocessing`, `ndarray`.
- **Многопоточность**: `rayon`.
- **Макросы**: `feature_names_list!`, `np_round2!`, `print_report!`.

## Запуск

```bash
printf "mean\n2\n" | cargo run --release
```
