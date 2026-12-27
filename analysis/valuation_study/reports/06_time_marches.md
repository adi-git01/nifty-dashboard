# Time marches: price, earnings, P/E, sector state and the engine, side by side

One row per September for 15 stocks: Hero, plus examples from each cycle. Quarterly rows are in `../results/cycles/time_marches.csv`. The stocks were picked as well-known examples, so they illustrate the cycles; they are not evidence that a rule works.

![Engine forecasts against actual prices](06_time_marches.png)

**How to read the tables.** Price, EPS, P/E, P/B, ROE and sector state are what was known that September, adjusted for later splits. EPS is the latest published annual figure, so it changes once a year. The engine columns are its one-year forecast made that day. For lenders the engine multiple is on book value (P/B); for some asset-heavy names it is on operating profit. The last two columns are what happened a year later. A dash means the engine gave no valid forecast or the year is not over.

## HEROMOTOCO (Autos)

The engine was closest on its 2017 and 2021 forecasts (6% and 7% off). In March 2025 (not a September row) it used 15.4x and a one-year bull value of ₹4,128; the price reached ₹5,710.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 3,995 | 179.5 | 22.3 | 7.7 | 34 | Clean Stage 2 | 20.7 | 3,069 | 3,820 | 3,254 | -19% |
| 2018 | 3,254 | 186.3 | 17.5 | 5.4 | 31 | Hard exit | 20.2 | 3,719 | 4,206 | 2,572 | -21% |
| 2019 | 2,572 | 172.4 | 14.9 | 3.9 | 26 | Hard exit | 15.7 | 2,601 | 2,903 | 3,006 | +17% |
| 2020 | 3,006 | 182.1 | 16.5 | 4.2 | 25 | Clean Stage 2 | 20.5 | 2,267 | 2,772 | 2,742 | -9% |
| 2021 | 2,742 | 146.1 | 18.8 | 3.6 | 19 | Hard exit | 19.0 | 3,035 | 3,491 | 2,838 | +3% |
| 2022 | 2,838 | 116.0 | 24.5 | 3.6 | 15 | Clean Stage 2 | 17.6 | 2,150 | 2,810 | 2,916 | +3% |
| 2023 | 2,916 | 140.6 | 20.7 | 3.5 | 17 | Clean Stage 2 | 22.6 | 3,774 | 4,400 | 5,455 | +87% |
| 2024 | 5,455 | 187.3 | 29.1 | 6.2 | 21 | Clean Stage 2 | 21.0 | 3,709 | 4,789 | 5,088 | -7% |
| 2025 | 5,088 | 218.9 | 23.2 | 5.3 | 23 | Clean Stage 2 | 22.9 | 4,286 | 5,288 | 5,450 | +7% |
| 2026 | 5,450 | 287.0 | 19.0 | 5.1 | 27 | Clean Stage 2 | – | – | – | – | – |

## BEL (Defence)

P/E moved from 14 to 22 while EPS barely rose (2020 to 2021). From the 2020 forecast on, the price passed the bull value every year.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 58 | 2.1 | 27.8 | 5.5 | 20 | Clean Stage 2 | 25.6 | 48 | 61 | 38 | -34% |
| 2018 | 38 | 2.0 | 19.3 | 3.4 | 18 | Hard exit | 18.7 | 40 | 46 | 34 | -9% |
| 2019 | 34 | 2.6 | 13.3 | 2.7 | 20 | Clean Stage 2 | 21.5 | 62 | 78 | 35 | +3% |
| 2020 | 35 | 2.5 | 14.1 | 2.6 | 18 | Clean Stage 2 | 18.6 | 48 | 60 | 62 | +76% |
| 2021 | 62 | 2.9 | 21.7 | 4.1 | 19 | Clean Stage 2 | 19.0 | 57 | 72 | 102 | +64% |
| 2022 | 102 | 3.3 | 31.1 | 6.1 | 20 | Clean Stage 2 | 18.2 | 59 | 74 | 133 | +30% |
| 2023 | 133 | 4.1 | 32.6 | 7.0 | 22 | Clean Stage 2 | 23.0 | 99 | 122 | 299 | +125% |
| 2024 | 299 | 5.5 | 54.9 | 13.4 | 24 | Hard exit | 28.8 | 157 | 199 | 369 | +23% |
| 2025 | 369 | 7.3 | 50.7 | 13.5 | 27 | Hard exit | 28.0 | 203 | 260 | 414 | +12% |
| 2026 | 414 | 8.3 | 50.0 | 12.6 | 25 | Clean Stage 2 | – | – | – | – | – |

## HAL (Defence)

EPS grew steadily and the P/E went from 11 to 41. The HARD_EXIT reading in 2018 was followed by −27%; those in 2024 and 2025 by only −7% and +11%.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2018 | 446 | 29.8 | 15.0 | 3.1 | 21 | Hard exit | 24.2 | 633 | 728 | 325 | -27% |
| 2020 | 463 | 43.1 | 10.7 | 2.3 | 22 | Clean Stage 2 | 12.6 | 476 | 609 | 688 | +49% |
| 2021 | 688 | 48.4 | 14.2 | 3.0 | 21 | Clean Stage 2 | 15.6 | 688 | 790 | 1,148 | +67% |
| 2022 | 1,148 | 76.0 | 15.1 | 4.0 | 26 | Clean Stage 2 | 15.9 | 825 | 1,010 | 1,950 | +70% |
| 2023 | 1,950 | 87.1 | 22.4 | 5.5 | 25 | Clean Stage 2 | 20.9 | 1,320 | 1,641 | 4,680 | +140% |
| 2024 | 4,680 | 114.0 | 41.1 | 10.7 | 26 | Hard exit | 18.9 | 1,918 | 2,512 | 4,333 | -7% |
| 2025 | 4,333 | 125.1 | 34.6 | 8.3 | 24 | Hard exit | 16.7 | 1,655 | 2,114 | 4,802 | +11% |
| 2026 | 4,802 | 136.3 | 35.2 | 7.8 | 22 | Clean Stage 2 | – | – | – | – | – |

## TATASTEEL (Steel)

The classic cyclical trap: P/E 30 on tiny EPS in 2020 was followed by +251%; P/E 3.3 on record EPS in 2022 was followed by +13%.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 61 | -4.2 | – | 1.6 | -11 | Clean Stage 2 | – | – | – | 60 | -1% |
| 2018 | 60 | 11.9 | 5.0 | 1.0 | 29 | Hard exit | 10.5 | 18 | 42 | 34 | -43% |
| 2019 | 34 | 9.1 | 3.8 | 0.5 | 13 | Hard exit | 5.5 | 19 | 59 | 41 | +20% |
| 2020 | 41 | 1.4 | 29.9 | 0.7 | 2 | Clean Stage 2 | – | – | – | 145 | +251% |
| 2021 | 145 | 6.3 | 23.2 | 2.2 | 11 | Clean Stage 2 | 16.1 | 42 | 139 | 108 | -25% |
| 2022 | 108 | 32.9 | 3.3 | 1.2 | 36 | Clean Stage 2 | 5.2 | 88 | 123 | 123 | +13% |
| 2023 | 123 | 7.2 | 17.1 | 1.3 | 8 | Clean Stage 2 | 12.6 | 209 | 313 | 153 | +24% |
| 2024 | 153 | -3.5 | – | 2.3 | -5 | Clean Stage 2 | – | – | – | 154 | +1% |
| 2025 | 154 | 2.7 | 56.4 | 2.0 | 4 | Hard exit | 18.6 | 116 | 330 | 184 | +19% |
| 2026 | 184 | 8.7 | 21.3 | 2.3 | 11 | Clean Stage 2 | – | – | – | – | – |

## JINDALSTEL (Steel)

Loss-making to 2020, so the engine often had no forecast. The best years started from losses.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 137 | -24.9 | – | 0.5 | -8 | Clean Stage 2 | – | – | – | 221 | +61% |
| 2018 | 221 | -14.6 | – | 0.8 | -5 | Hard exit | – | – | – | 97 | -56% |
| 2019 | 97 | -17.0 | – | 0.4 | -8 | Hard exit | – | – | – | 205 | +112% |
| 2020 | 205 | -1.1 | – | 0.8 | -1 | Clean Stage 2 | – | – | – | 377 | +84% |
| 2021 | 377 | 35.6 | 10.6 | 1.4 | 13 | Clean Stage 2 | 15.9 | 130 | 479 | 433 | +15% |
| 2022 | 433 | 56.4 | 7.7 | 1.5 | 19 | Clean Stage 2 | 13.8 | 518 | 1,123 | 684 | +58% |
| 2023 | 684 | 31.1 | 22.0 | 2.3 | 10 | Clean Stage 2 | – | – | – | 970 | +42% |
| 2024 | 970 | 58.2 | 16.7 | 2.2 | 13 | Clean Stage 2 | 17.6 | 786 | 1,754 | 946 | -3% |
| 2025 | 946 | 27.6 | 34.3 | 2.1 | 6 | Hard exit | 18.8 | 700 | 1,585 | 1,193 | +26% |
| 2026 | 1,193 | 33.0 | 36.1 | 2.4 | 7 | Clean Stage 2 | – | – | – | – | – |

## BALRAMCHIN (Sugar)

In 2017 the engine used 30x at peak sugar earnings and valued a ₹172 stock at ₹898; it fell 55%. That is the engine's worst single error here.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 172 | 25.2 | 6.8 | 2.6 | 38 | Clean Stage 2 | 30.2 | 898 | 1,194 | 76 | -55% |
| 2018 | 76 | 10.1 | 7.5 | 1.1 | 14 | Hard exit | 8.8 | 121 | 170 | 133 | +74% |
| 2019 | 133 | 25.2 | 5.3 | 1.4 | 27 | Hard exit | 5.5 | 108 | 152 | 147 | +11% |
| 2020 | 147 | 23.6 | 6.2 | 1.3 | 22 | Clean Stage 2 | 8.1 | 174 | 243 | 369 | +150% |
| 2021 | 369 | 22.9 | 16.2 | 3.0 | 18 | Clean Stage 2 | 10.0 | 231 | 319 | 350 | -5% |
| 2022 | 350 | 22.8 | 15.4 | 2.6 | 17 | Hard exit | 9.8 | 222 | 300 | 390 | +11% |
| 2023 | 390 | 14.1 | 27.7 | 2.7 | 10 | Clean Stage 2 | 9.8 | 137 | 182 | 599 | +53% |
| 2024 | 599 | 26.5 | 22.6 | 3.5 | 16 | Clean Stage 2 | 13.4 | 276 | 347 | 536 | -10% |
| 2025 | 536 | 21.6 | 24.8 | 2.9 | 12 | Hard exit | 22.2 | 339 | 443 | 694 | +29% |
| 2026 | 694 | 18.7 | 37.0 | 3.4 | 9 | Clean Stage 2 | – | – | – | – | – |

## TRIVENI (Sugar)

Same 2017 error (27.5x). The 2023 EPS includes a large one-off gain, so its 3.8x P/E is not real cheapness.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 95 | 9.8 | 9.7 | 2.9 | 30 | Clean Stage 2 | 27.5 | 318 | 414 | 38 | -60% |
| 2018 | 38 | 4.6 | 8.2 | 1.0 | 13 | Hard exit | 11.9 | 57 | 80 | 53 | +41% |
| 2019 | 53 | 8.4 | 6.4 | 1.2 | 19 | Clean Stage 2 | 6.6 | 38 | 53 | 70 | +31% |
| 2020 | 70 | 13.5 | 5.2 | 1.3 | 25 | Clean Stage 2 | 12.8 | 185 | 252 | 173 | +147% |
| 2021 | 173 | 12.2 | 14.2 | 2.7 | 19 | Clean Stage 2 | 10.4 | 152 | 204 | 236 | +36% |
| 2022 | 236 | 17.5 | 13.4 | 3.0 | 22 | Clean Stage 2 | 10.4 | 155 | 209 | 314 | +33% |
| 2023 | 314 | 81.9 | 3.8 | 2.6 | 67 | Clean Stage 2 | 11.8 | 225 | 297 | 477 | +52% |
| 2024 | 477 | 18.1 | 26.4 | 3.6 | 14 | Clean Stage 2 | 12.5 | 200 | 259 | 352 | -26% |
| 2025 | 352 | 11.1 | 31.7 | 2.4 | 8 | Hard exit | 17.2 | 166 | 242 | 296 | -16% |
| 2026 | 296 | 12.3 | 24.1 | 1.9 | 8 | Clean Stage 2 | – | – | – | – | – |

## SBIN (PSU banks)

The P/E was useless through the 2017 to 2019 losses. In HARD_EXIT in 2020 and 2021 the stock still returned +101% and +25%.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 278 | 0.3 | – | 1.0 | -0 | Hard exit | – | – | – | 310 | +11% |
| 2018 | 310 | -5.1 | – | 1.2 | -2 | Hard exit | – | – | – | 274 | -12% |
| 2019 | 274 | 2.6 | 106.1 | 1.1 | 1 | Hard exit | – | – | – | 212 | -23% |
| 2020 | 212 | 22.1 | 9.6 | 0.8 | 8 | Hard exit | 0.5 | 126 | 236 | 426 | +101% |
| 2021 | 426 | 25.1 | 17.0 | 1.5 | 9 | Hard exit | 0.5 | 155 | 481 | 531 | +25% |
| 2022 | 531 | 39.6 | 13.4 | 1.6 | 12 | Start | 1.1 | 387 | 611 | 561 | +6% |
| 2023 | 561 | 62.4 | 9.0 | 1.4 | 16 | Clean Stage 2 | 1.7 | 720 | 1,495 | 816 | +45% |
| 2024 | 816 | 75.2 | 10.8 | 1.8 | 17 | Hard exit | 1.6 | 807 | 944 | 802 | -2% |
| 2025 | 802 | 86.9 | 9.2 | 1.5 | 16 | Hard exit | 1.6 | 940 | 1,047 | 1,060 | +32% |
| 2026 | 1,060 | 90.2 | 11.7 | 1.7 | 14 | Clean Stage 2 | – | – | – | – | – |

## CANBK (PSU banks)

P/B went from 0.3 to 1.1 as return on equity went from negative to 17%.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 68 | 4.5 | 14.9 | 0.6 | 4 | Hard exit | 0.5 | 63 | 73 | 57 | -16% |
| 2018 | 57 | -10.8 | – | 0.6 | -10 | Hard exit | – | – | – | 44 | -22% |
| 2019 | 44 | 1.6 | 27.6 | 0.5 | 2 | Hard exit | 0.5 | 45 | 52 | 22 | -51% |
| 2020 | 22 | -3.9 | – | 0.3 | -5 | Hard exit | – | – | – | 32 | +48% |
| 2021 | 32 | 3.5 | 9.1 | 0.4 | 5 | Hard exit | 0.5 | 35 | 40 | 48 | +52% |
| 2022 | 48 | 6.8 | 7.1 | 0.6 | 9 | Start | 0.5 | 43 | 54 | 64 | +33% |
| 2023 | 64 | 12.4 | 5.2 | 0.8 | 14 | Clean Stage 2 | 1.1 | 109 | 276 | 112 | +74% |
| 2024 | 112 | 16.8 | 6.6 | 1.1 | 17 | Hard exit | 1.3 | 151 | 170 | 104 | -7% |
| 2025 | 104 | 19.3 | 5.4 | 0.9 | 17 | Hard exit | 1.3 | 174 | 196 | 127 | +22% |
| 2026 | 127 | 19.7 | 6.4 | 1.1 | 17 | Clean Stage 2 | – | – | – | – | – |

## ICICIBANK (Private banks)

HARD_EXIT in seven of nine Septembers, and the price rose after six of those seven. Until 2022 the engine's book multiple was between a quarter and about 60% of the market's.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 298 | 15.9 | 18.7 | 2.0 | 11 | Hard exit | 1.2 | 199 | 308 | 343 | +15% |
| 2018 | 343 | 12.0 | 28.6 | 2.3 | 8 | Hard exit | 0.9 | 142 | 202 | 410 | +20% |
| 2019 | 410 | 6.6 | 62.1 | 2.7 | 5 | Hard exit | 1.0 | 135 | 155 | 395 | -4% |
| 2020 | 395 | 14.8 | 26.7 | 2.4 | 9 | Hard exit | 0.7 | 116 | 229 | 719 | +82% |
| 2021 | 719 | 26.6 | 27.1 | 3.5 | 13 | Hard exit | 1.1 | 257 | 476 | 887 | +23% |
| 2022 | 887 | 36.1 | 24.6 | 3.6 | 15 | Start | 1.8 | 499 | 1,003 | 959 | +8% |
| 2023 | 959 | 48.7 | 19.7 | 3.3 | 16 | Clean Stage 2 | 2.3 | 779 | 1,577 | 1,229 | +28% |
| 2024 | 1,229 | 63.0 | 19.5 | 3.5 | 18 | Hard exit | 2.2 | 912 | 1,438 | 1,398 | +14% |
| 2025 | 1,398 | 71.7 | 19.5 | 3.4 | 17 | Hard exit | 2.2 | 1,028 | 1,633 | 1,454 | +4% |
| 2026 | 1,454 | 75.7 | 19.2 | 3.1 | 16 | Clean Stage 2 | – | – | – | – | – |

## INDUSINDBK (Private banks)

A bank where low valuation did not protect: −55% after September 2019 and −48% after September 2024.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 1,657 | 48.0 | 34.6 | 4.8 | 14 | Hard exit | 1.6 | 638 | 1,037 | 1,907 | +15% |
| 2018 | 1,907 | 60.1 | 31.7 | 4.8 | 15 | Hard exit | 2.2 | 1,012 | 1,305 | 1,396 | -27% |
| 2019 | 1,396 | 54.8 | 25.5 | 3.2 | 12 | Hard exit | 1.8 | 900 | 1,064 | 630 | -55% |
| 2020 | 630 | 64.3 | 9.8 | 1.3 | 13 | Hard exit | 1.5 | 862 | 949 | 992 | +57% |
| 2021 | 992 | 37.9 | 26.2 | 1.8 | 7 | Hard exit | 1.3 | 812 | 1,008 | 1,107 | +12% |
| 2022 | 1,107 | 62.0 | 17.9 | 1.8 | 10 | Start | 1.2 | 834 | 1,223 | 1,378 | +24% |
| 2023 | 1,378 | 95.9 | 14.4 | 1.9 | 14 | Clean Stage 2 | 1.5 | 1,140 | 1,573 | 1,425 | +3% |
| 2024 | 1,425 | 115.3 | 12.4 | 1.8 | 14 | Hard exit | 1.4 | 1,297 | 1,613 | 740 | -48% |
| 2025 | 740 | 33.1 | 22.4 | 0.9 | 4 | Hard exit | 0.8 | 659 | 807 | 1,017 | +37% |
| 2026 | 1,017 | 11.4 | 89.1 | 1.2 | 1 | Clean Stage 2 | – | – | – | – | – |

## BAJFINANCE (NBFC)

The engine valued it at roughly a quarter to two fifths of its price until 2020 and the price kept rising. From 2021 to 2024 the price went nowhere while EPS tripled, so the P/E fell from 103 to 31.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 178 | 3.3 | 53.4 | 10.2 | 19 | Clean Stage 2 | 3.2 | 66 | 83 | 286 | +60% |
| 2018 | 286 | 4.3 | 66.1 | 10.4 | 16 | Hard exit | 2.3 | 73 | 102 | 333 | +17% |
| 2019 | 333 | 6.9 | 48.2 | 9.8 | 20 | Hard exit | 2.4 | 97 | 156 | 349 | +5% |
| 2020 | 349 | 8.8 | 39.9 | 6.5 | 16 | Hard exit | 2.4 | 151 | 251 | 752 | +116% |
| 2021 | 752 | 7.3 | 102.7 | 12.3 | 12 | Trim | 2.9 | 200 | 281 | 731 | -3% |
| 2022 | 731 | 11.6 | 62.9 | 10.1 | 16 | Start | 3.5 | 289 | 356 | 716 | -2% |
| 2023 | 716 | 19.0 | 37.7 | 8.0 | 21 | Clean Stage 2 | 3.9 | 414 | 571 | 720 | +1% |
| 2024 | 720 | 23.4 | 30.8 | 5.8 | 19 | Clean Stage 2 | 4.0 | 588 | 828 | 878 | +22% |
| 2025 | 878 | 26.8 | 32.8 | 5.7 | 17 | Hard exit | 3.0 | 537 | 999 | 1,057 | +20% |
| 2026 | 1,057 | 30.6 | 34.6 | 5.9 | 17 | Clean Stage 2 | – | – | – | – | – |

## MUTHOOTFIN (NBFC)

The best-behaved lender: values were close to price in most years.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 476 | 30.0 | 15.9 | 2.9 | 18 | Clean Stage 2 | 2.4 | 437 | 541 | 409 | -14% |
| 2018 | 409 | 45.7 | 9.0 | 2.1 | 24 | Hard exit | 2.3 | 521 | 583 | 607 | +48% |
| 2019 | 607 | 51.9 | 11.7 | 2.5 | 21 | Hard exit | 2.0 | 574 | 720 | 1,147 | +89% |
| 2020 | 1,147 | 78.2 | 14.7 | 3.9 | 27 | Hard exit | 2.1 | 729 | 1,394 | 1,514 | +32% |
| 2021 | 1,514 | 94.8 | 16.0 | 3.9 | 24 | Trim | 3.4 | 1,599 | 2,364 | 1,055 | -30% |
| 2022 | 1,055 | 100.1 | 10.5 | 2.3 | 22 | Start | 2.8 | 1,582 | 2,253 | 1,260 | +19% |
| 2023 | 1,260 | 90.0 | 14.0 | 2.4 | 17 | Clean Stage 2 | 2.6 | 1,616 | 2,665 | 1,966 | +56% |
| 2024 | 1,966 | 107.7 | 18.3 | 3.2 | 18 | Clean Stage 2 | 3.0 | 2,049 | 2,297 | 2,638 | +34% |
| 2025 | 2,638 | 132.8 | 19.9 | 3.6 | 18 | Hard exit | 2.8 | 2,345 | 3,170 | 2,978 | +13% |
| 2026 | 2,978 | 263.8 | 11.3 | 3.1 | 27 | Clean Stage 2 | – | – | – | – | – |

## CREDITACC (MFI)

Microfinance earnings swing hard: EPS 91, then 33 a year later. P/E was lowest (about 10, in December 2024 to March 2025) just before the drop.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2020 | 718 | 23.2 | 31.0 | 3.8 | 12 | Hard exit | 1.2 | 261 | 411 | 702 | -2% |
| 2021 | 702 | 8.6 | 81.6 | 2.9 | 4 | Trim | 1.5 | 384 | 444 | 998 | +42% |
| 2022 | 998 | 22.6 | 44.0 | 3.7 | 8 | Start | 2.3 | 661 | 775 | 1,416 | +42% |
| 2023 | 1,416 | 52.9 | 26.8 | 4.3 | 16 | Clean Stage 2 | 2.3 | 833 | 983 | 1,221 | -14% |
| 2024 | 1,221 | 90.7 | 13.5 | 3.0 | 22 | Clean Stage 2 | 3.0 | 1,514 | 2,020 | 1,400 | +15% |
| 2025 | 1,400 | 33.3 | 42.1 | 3.2 | 8 | Hard exit | 1.0 | 475 | 563 | 1,364 | -3% |
| 2026 | 1,364 | 48.5 | 28.1 | 2.8 | 10 | Clean Stage 2 | – | – | – | – | – |

## HINDALCO (Other metals)

P/E 30 on falling EPS in 2021, 7 on record EPS in 2022.

| Sep | Price ₹ | EPS ₹ | P/E | P/B | ROE % | Sector state | Engine multiple | Engine base ₹ | Engine bull ₹ | Price a year later ₹ | Change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017 | 238 | 8.5 | 28.1 | 1.1 | 4 | Clean Stage 2 | 30.4 | 278 | 391 | 238 | -0% |
| 2018 | 238 | 27.1 | 8.8 | 1.0 | 11 | Clean Stage 2 | 15.5 | 175 | 345 | 184 | -22% |
| 2019 | 184 | 24.5 | 7.5 | 0.7 | 10 | Hard exit | 5.7 | 142 | 192 | 185 | +0% |
| 2020 | 185 | 16.8 | 11.0 | 0.7 | 6 | Clean Stage 2 | 10.8 | 162 | 224 | 468 | +153% |
| 2021 | 468 | 15.5 | 30.2 | 1.6 | 5 | Clean Stage 2 | 10.5 | 245 | 321 | 439 | -6% |
| 2022 | 439 | 61.1 | 7.2 | 1.3 | 18 | Hard exit | 8.8 | 598 | 700 | 460 | +5% |
| 2023 | 460 | 44.9 | 10.2 | 1.1 | 11 | Clean Stage 2 | 13.1 | 613 | 832 | 701 | +53% |
| 2024 | 701 | 45.2 | 15.5 | 1.5 | 10 | Trim | 13.3 | 718 | 913 | 704 | +0% |
| 2025 | 704 | 71.2 | 9.9 | 1.3 | 13 | Hard exit | 18.2 | 1,337 | 1,531 | 1,015 | +44% |
| 2026 | 1,015 | 59.6 | 17.0 | 1.7 | 10 | Clean Stage 2 | – | – | – | – | – |
