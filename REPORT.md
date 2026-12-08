1.1
По результатам `results/depth_results.json`:
- 1 слой (Linear, params 7850): final_test_acc = 0.9235, время ~57.13 с
- 2 слоя (params 101770): final_test_acc = 0.9724, время ~54.57 с
- 3 слоя (params 118282): final_test_acc = 0.9759, время ~56.94 с
- 5 слоёв (params 151306): final_test_acc = 0.9766, время ~57.83 с
- 7 слоёв (params 184330): final_test_acc = 0.9722, время ~58.04 с

Итого: однослойная сеть даёт заметно ниже точность (~0.924), сети с >= 2 слоями дают ~0.972–0.977. Рост числа слоёв выше 2–3 не даёт устойчивого прироста `test_acc` (наблюдаются колебания), при этом время обучения в этой выборке растёт с глубиной (особенно при переходе к большим моделям в целом), но разница между 1–3 слоями небольшая.

Вывод: оптимально 2–3 слоя как компромисс между качеством (значимо лучше 1 слоя) и временем/сложностью; дальнейшее углубление не даёт гарантированного улучшения `test_acc`.

1.2
Данные из `results/depth_results.json`.

Без регуляризации (`no_regularization`), final_test_acc:
- 1 слой: 0.9235 (57.13 с)
- 2 слоя: 0.9724 (54.57 с)
- 3 слоя: 0.9759 (56.94 с)
- 5 слоёв: 0.9766 (57.83 с)
- 7 слоёв: 0.9722 (58.04 с)

С Dropout и BatchNorm (`dropout_batchnorm`), final_test_acc:
- 1 слой: 0.9243 (gap ~ -0.00055, 53.20 с)
- 2 слоя: 0.9718 (gap ~ -0.00793, 54.88 с)
- 3 слоя: 0.9778 (gap ~ -0.01532, 55.79 с)
- 5 слоёв: 0.9758 (gap ~ -0.02138, 58.15 с)
- 7 слоёв: 0.9720 (gap ~ -0.02603, 60.06 с)

Наблюдения: добавление Dropout+BatchNorm даёт сопоставимую или слегка лучшую `test_acc` на глубинах 3–5 (лучший в этой группе - 3 слоя, 0.9778), а также увеличивает разрыв train-test при большей глубине (признак регуляризации/другой динамики обучения). В целом качество в топовых конфигурациях около ~0.976–0.978 по `test_acc` на этих прогонах.

2.1
По `results/width_results.json`:
- narrow_64_32_16 [64,32,16], params 53018: final_test_acc = 0.9663
- medium_256_128_64 [256,128,64], params 242762: final_test_acc = 0.9755
- wide_1024_512_256 [1024,512,256], params 1462538: final_test_acc = 0.9760
- very_wide_2048_1024_512 [2048,1024,512], params 4235786: final_test_acc = 0.9775

Лучший результат в сравнении ширин - `very_wide_2048_1024_512` (0.9775), худший - `narrow_64_32_16` (0.9663). При этом рост ширины даёт прирост `test_acc`, но с увеличением числа параметров и времени.

Grid-search (`grid_search`, best_test_acc):
- 64: narrowing 0.9618, constant 0.9564, widening 0.9430
- 256: narrowing 0.9757, constant 0.9761, widening 0.9716
- 1024: narrowing 0.9756, constant 0.9802, widening 0.9759

Лучший среди grid-search - `1024_constant` [1024,1024,1024] (best_test_acc 0.9802).

3.1
По `results/regularization_results.json` (`comparison`, финальные `final_test_acc`):
- no_regularization: 0.9762
- dropout_0.1: 0.9800
- dropout_0.3: 0.9761
- dropout_0.5: 0.9736
- batchnorm_only: 0.9791
- dropout_0.3_batchnorm: 0.9806
- l2_weight_decay: 0.9769

Лучшие в этой группе: `dropout_0.3_batchnorm` (0.9806), `dropout_0.1` (0.9800), `batchnorm_only` (0.9791). Худшие/слабее: `dropout_0.5` (0.9736), `dropout_0.3` (0.9761), `no_regularization` (0.9762) (отличия небольшие, в пределах ~0.7 п.п.).

3.2
По `results/regularization_results.json` (`adaptive`, `final_test_acc`):
- adaptive_dropout: 0.9773
- batchnorm_momentum_0.1: 0.9816
- batchnorm_momentum_0.9: 0.9752
- adaptive_batchnorm_momentum: 0.9809
- dropout_bn_l2: 0.9829

Лучший результат: `dropout_bn_l2` (0.9829). Далее: `batchnorm_momentum_0.1` (0.9816), `adaptive_batchnorm_momentum` (0.9809). Слабее в этом наборе: `batchnorm_momentum_0.9` (0.9752).

Примечание: интерпретация названий ключей сделана по значениям из файла; формулировки можно уточнить в коде экспериментов при необходимости.
