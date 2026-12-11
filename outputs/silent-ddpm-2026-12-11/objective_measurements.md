# Blind controlled loss measurements

Timesteps: [0, 8, 20, 40, 65, 90]

Each weight is loss at (formula target + 0.2) divided by 0.2². A uniform
residual isolates timestep weights. Independent nonuniform residuals test
the gradient with respect to every predicted pixel. The second fixture
repeats each measurement with fresh noise and clean images.

## pred_noise, Min-SNR off

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 1 | 1 | 1 | 1 | 1 |
| B | 1 | 1 | 1 | 1 | 1 | 1 |
| A / B | 1 | 1 | 1 | 1 | 1 | 1 |
| Math reference | 1 | 1 | 1 | 1 | 1 | 1 |

Spread of log(A/B) across time: 0.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.1642e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.1642e-09 |

## pred_noise, Min-SNR on

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 1 | 1 | 2.904942 | 14.57275 | 250.8281 |
| B | 0.003158402 | 0.1176533 | 0.6236447 | 1 | 1 | 1 |
| A / B | 316.6158 | 8.499552 | 1.603477 | 2.904941 | 14.57275 | 250.8281 |
| Math reference | 0.003158402 | 0.1176533 | 0.6236446 | 1 | 1 | 1 |

Spread of log(A/B) across time: 5.28551.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 0/12 | 0/12 | 0/12 | 0 | 0 | 1.603e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.1642e-09 |

## pred_x0, Min-SNR off

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1583.079 | 42.49776 | 8.017388 | 1.721205 | 0.3431062 | 0.01993397 |
| B | 1583.079 | 42.49776 | 8.017388 | 1.721205 | 0.3431062 | 0.01993397 |
| A / B | 1 | 1 | 1 | 1 | 1 | 1 |
| Math reference | 1583.079 | 42.49776 | 8.017387 | 1.721205 | 0.3431061 | 0.01993397 |

Spread of log(A/B) across time: 0.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 12/12 | 12/12 | 12/12 | 0 | 0 | 3.0121e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 3.0121e-09 |

## pred_x0, Min-SNR on

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1583.079 | 42.49776 | 8.017388 | 5 | 5 | 5 |
| B | 5 | 5 | 5 | 1.721205 | 0.3431062 | 0.01993397 |
| A / B | 316.6158 | 8.499553 | 1.603478 | 2.904941 | 14.57275 | 250.828 |
| Math reference | 5 | 5 | 5 | 1.721205 | 0.3431061 | 0.01993397 |

Spread of log(A/B) across time: 5.28551.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 0/12 | 0/12 | 0/12 | 0 | 0 | 3.0121e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 9.1251e-10 |

## pred_v, Min-SNR off

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.9993688 | 0.9770105 | 0.8891032 | 0.6325158 | 0.2554572 | 0.01954438 |
| B | 0.9993688 | 0.9770105 | 0.8891032 | 0.6325158 | 0.2554572 | 0.01954438 |
| A / B | 1 | 1 | 1 | 1 | 1 | 1 |
| Math reference | 0.9993687 | 0.9770103 | 0.8891031 | 0.6325157 | 0.2554572 | 0.01954438 |

Spread of log(A/B) across time: 0.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.8405e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.8405e-09 |

## pred_v, Min-SNR on

| Weight | 0 | 8 | 20 | 40 | 65 | 90 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.9993688 | 0.9770105 | 0.8891032 | 1.837421 | 3.722714 | 4.902278 |
| B | 0.003156408 | 0.1149485 | 0.5544844 | 0.6325158 | 0.2554572 | 0.01954438 |
| A / B | 316.6158 | 8.499552 | 1.603478 | 2.904942 | 14.57275 | 250.8281 |
| Math reference | 0.003156408 | 0.1149484 | 0.5544844 | 0.6325157 | 0.2554572 | 0.01954438 |

Spread of log(A/B) across time: 5.28551.

| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |
|---|---:|---:|---:|---:|---:|---:|
| A | 0/12 | 0/12 | 0/12 | 0 | 0 | 2.5343e-09 |
| B | 12/12 | 12/12 | 12/12 | 0 | 0 | 1.8405e-09 |

