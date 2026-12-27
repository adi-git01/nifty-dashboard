# Cycle laboratory
## 1. Approaches, written down BEFORE any score was looked at (2026-12-27)
Target: ln(price one year later / fair value). Tilts are fitted on return MINUS that date's market median, so no rule can learn the direction of the market.
Fitted numbers come only from other cycle groups AND other calendar years than the row being scored (both held out together). Overlapping years are also dropped: a training date must be at least 12 months from the test date.

| id | rule | fitted numbers |
|---|---|---|
| A0 | price unchanged (benchmark) | 0 |
| A1 | today's multiple kept x engine's forecast earnings (engine panel only) | 0 |
| A2 | engine as is (engine panel only) | 0 |
| B1 | P/B pulled ALL the way to what its through-cycle ROE deserves (ln P/B = a + c x avg ROE, fitted per group and date on as-of data) | 0 |
| B2 | same, only a share k of the way | 1 |
| C1 | through-cycle earnings (book x avg ROE) x the stock's own past median P/E on such earnings, whole way | 0 |
| C2 | same, only a share k of the way | 1 |
| D1 | nudge by sector state (4 states), off in washouts (whole-market breadth above 200DMA under 25%) | 4 |
| D2 | nudge by improving / worsening state over 2 quarters (HARD_EXIT to START_v3 or CLEAN_STAGE2 = +1, the reverse = -1), off in washouts | 1 |
| E1 | nudge by ROE less own average ROE, and margin less own average margin | 2 |
| U1 | user's upswing rule: healthy sector state (START_v3 or CLEAN_STAGE2) AND EPS up over 15% = +1; HARD_EXIT AND EPS down = -1; off in washouts | 1 |

A rule is adopted only if, held out, it beats BOTH A0 and A1 on typical miss, in most groups and most years, and ranks later returns with the right sign in most years. Otherwise the frozen rule keeps today's multiple.


Notes on the list: it was written before any score. The first data file was then found faulty (book value spikes, results dated too early in Jun-2020 and Jun-2021). First-version scores had been seen by then and were discarded; the list and definitions did not change. Eight tilts (B1-U1) were tried, each once per panel, plus three centres (A0-A2): 11 approaches.
MFI/small finance has under 5 companies per date, so B1/B2 leave it unchanged there.

## 2. Verdict
No cycle rule passed the adoption test. Frozen rule: keep today's multiple (fv = E_base x m0 + K), with a band width of its own for cycle groups. This rule itself does NOT beat price unchanged at 1 year (typical miss 41.7% vs 38.1%, better on 2 of 6 dates).
Independent evidence: 6 yearly start dates and 20 overlapping quarterly dates, but about one market top (Dec-2017) and one market bottom (Jun-2020). P/B lows fell in Jun-2020 in all 8 groups, so the groups are not 8 separate cycles.

## 3. Held-out scores, quarterly panel (1,246 rows, 90 companies, 20 dates)
miss/bias in %, miss_exmkt = after removing that date's median stock. dates_won/lost are against A0.
```
rows 1246 companies 90 dates 20
                                        miss   bias  miss_exmkt  mean_abs groups_won years_won dates_won  dates_lost   rank yrs_pos
rule                                                                                                                               
A0 price unchanged                    37.228  3.060      27.639     0.390        0/8       0/6      0/20           0    NaN       -
B1 P/B to avg-ROE level               61.754  3.346      52.751     0.618        0/8       0/6      2/20          18  0.043     3/6
B2 share of that                      37.505  3.107      28.029     0.395        0/8       1/6      7/20          10 -0.224     0/6
C1 through-cycle EPS x own normal PE  43.367 -7.389      36.286     0.458        1/8       1/6      2/20          12 -0.051     1/4
C2 share of that                      37.667  2.970      27.549     0.392        1/8       2/6      6/20           5 -0.083     1/4
D1 sector state                       37.669  4.283      27.236     0.399        1/8       2/6      6/20          13 -0.134     2/6
D2 state change                       38.024  2.622      27.780     0.392        1/8       0/6      4/20          10 -0.002     3/5
E1 ROE and margin vs own avg          37.117  3.658      27.443     0.392        1/8       2/6      5/20          15  0.068     4/6
U1 upswing + EPS boom                 37.659  3.556      27.093     0.391        3/8       1/6      7/20          11  0.028     3/6

miss by group
cyc                                   Defence  MFI/small finance  NBFC  Other metals  PSU banks  Private banks  Steel  Sugar
A0 price unchanged                       38.1               25.8  39.6          29.0       40.5           25.1   45.0   49.3
B1 P/B to avg-ROE level                  49.1               25.8  96.6          44.5       42.1           64.3   57.7   71.7
B2 share of that                         38.1               25.8  40.8          29.0       40.5           25.1   45.0   49.3
C1 through-cycle EPS x own normal PE     40.7               60.6  46.5          37.5       40.5           33.3   40.7   62.4
C2 share of that                         38.1               25.8  41.0          30.9       40.5           25.1   45.0   49.3
D1 sector state                          34.0               26.7  39.9          31.8       41.2           25.2   49.8   51.8
D2 state change                          39.6               25.8  40.6          33.0       41.6           25.1   46.0   49.3
E1 ROE and margin vs own avg             38.4               25.7  40.0          30.4       41.6           26.0   45.3   50.2
U1 upswing + EPS boom                    38.4               25.8  39.3          27.7       40.2           26.2   45.2   51.2

miss by start year
date                                  2016  2017  2018  2019  2020  2021
A0 price unchanged                    46.8  33.0  35.7  40.8  57.5  25.2
B1 P/B to avg-ROE level               71.0  40.2  51.8  70.3  83.5  77.0
B2 share of that                      48.3  33.5  35.6  41.9  58.0  26.2
C1 through-cycle EPS x own normal PE  46.8  33.0  48.8  66.8  47.8  33.9
C2 share of that                      46.8  33.0  35.2  43.3  57.2  25.9
D1 sector state                       52.9  33.0  34.6  45.4  60.2  26.9
D2 state change                       46.8  33.2  38.9  41.9  58.3  25.7
E1 ROE and margin vs own avg          47.1  32.7  37.2  40.7  58.4  26.3
U1 upswing + EPS boom                 47.9  32.4  36.8  41.5  58.5  25.8

without Jun-2020 and Jun-2021
                                        miss   bias  miss_exmkt  mean_abs groups_won years_won dates_won  dates_lost   rank yrs_pos
rule                                                                                                                               
A0 price unchanged                    35.883  0.072      27.282     0.375        0/8       0/6      0/18           0    NaN       -
B1 P/B to avg-ROE level               58.553  0.311      50.536     0.598        1/8       0/6      1/18          17  0.030     3/6
B2 share of that                      36.256 -0.011      27.942     0.380        0/8       2/6      7/18           9 -0.222     0/6
C1 through-cycle EPS x own normal PE  44.939 -9.520      36.111     0.459        1/8       0/6      1/18          11 -0.086     0/4
C2 share of that                      36.097 -0.154      27.301     0.378        1/8       1/6      6/18           4 -0.117     0/4
D1 sector state                       36.860  1.490      27.163     0.385        4/8       2/6      6/18          12 -0.094     2/6
D2 state change                       37.048 -0.185      27.424     0.378        2/8       0/6      4/18          10 -0.002     3/5
E1 ROE and margin vs own avg          36.370 -0.129      27.167     0.377        1/8       3/6      5/18          13  0.087     5/6
U1 upswing + EPS boom                 35.955  0.282      26.605     0.376        4/8       2/6      7/18          10  0.040     4/6

IN-SAMPLE coefficients per group and in the control (diagnostic only)
                    CONTROL  Defence  MFI/small finance  NBFC  Other metals  PSU banks  Private banks  Steel  Sugar
B2 pb_gap             -0.01    -0.32               0.00 -0.09          0.18       0.27          -0.09   0.17   0.00
C2 pe_gap              0.02     0.27              -0.42 -0.07          0.10       0.07          -0.16   0.35   0.28
D1 s_START_v3          0.10     0.03               0.00 -0.14          0.00      -0.23          -0.03   0.00   0.67
D1 s_CLEAN_STAGE2      0.04     0.02              -0.27 -0.07          0.02      -0.22          -0.14   0.18  -0.02
D1 s_SOFT_TRIM_50%     0.00     0.00               0.30 -0.00          0.19       0.00           0.00   0.27  -0.13
D1 s_HARD_EXIT         0.01     0.02              -0.19  0.01         -0.04      -0.16          -0.00  -0.09   0.20
D2 d_state             0.03    -0.07              -0.17 -0.09          0.17      -0.06          -0.15   0.11   0.00
E1 roe_gap            -0.08    -5.60             -11.44 -0.01         -1.08      -1.00           1.78  -0.20  -1.02
E1 opm_gap            -0.19     5.41               2.46 -0.40          0.83       1.27          -0.89  -0.09   0.88
U1 boom                0.02    -0.11              -0.24 -0.08         -0.05       0.10          -0.06   0.08  -0.17

```
## 4. Held-out scores, engine panel, 1 year (324 rows, 84 companies, 6 dates)
```
engine rows 324 with march match 312 breadth by date {Timestamp('2017-09-01 00:00:00'): 0.77, Timestamp('2018-09-01 00:00:00'): 0.5, Timestamp('2019-09-01 00:00:00'): 0.29, Timestamp('2020-03-31 00:00:00'): 0.0, Timestamp('2020-09-01 00:00:00'): 0.67, Timestamp('2021-09-01 00:00:00'): 0.89}
companies 84 dates 6
                                           miss    bias  miss_exmkt  mean_abs groups_won years_won dates_won  dates_lost   rank yrs_pos
rule                                                                                                                                   
A0 price unchanged                       38.146  11.241      22.617     0.409        0/8       0/5       0/6           0    NaN       -
A1 today's multiple x forecast EPS       41.677   6.472      27.092     0.437        5/8       1/5       2/6           4  0.015     3/5
A2 engine as is                          84.223  41.792      72.982     0.707        2/8       0/5       1/6           5 -0.174     0/5
A1+B1 P/B to avg-ROE level               64.745   5.370      65.390     0.626        2/8       1/5       1/6           5 -0.121     1/5
A1+B2 share of that                      41.206   6.754      28.103     0.436        5/8       1/5       2/6           4 -0.045     2/5
A1+C1 through-cycle EPS x own normal PE  42.159 -11.442      48.841     0.477        3/8       1/5       2/6           4 -0.027     2/5
A1+C2 share of that                      40.986   5.798      27.973     0.436        5/8       1/5       2/6           4  0.007     3/5
A1+D1 sector state                       43.693   6.936      31.342     0.452        4/8       1/5       2/6           4  0.015     3/5
A1+D2 state change                       41.147   5.688      28.125     0.435        5/8       1/5       2/6           4  0.015     3/5
A1+E1 ROE and margin vs own avg          43.945   7.495      28.126     0.441        4/8       1/5       2/6           4  0.066     4/5
A1+U1 upswing + EPS boom                 41.998   6.226      27.069     0.437        5/8       1/5       2/6           4  0.016     2/5

miss by group
cyc                                      Defence  MFI/small finance  NBFC  Other metals  PSU banks  Private banks  Steel  Sugar
A0 price unchanged                          40.5               43.1  45.6          21.7       53.4           20.6   38.2   58.7
A1 today's multiple x forecast EPS          46.4               35.2  43.8          37.6       46.0           14.3   76.2   47.7
A2 engine as is                             39.4              123.8  75.8         113.4       41.5           98.8   97.8   83.2
A1+B1 P/B to avg-ROE level                  47.8               35.2  92.4          38.1       47.6           59.3   83.2   71.0
A1+B2 share of that                         46.4               35.2  43.2          37.6       46.0           14.3   76.2   47.7
A1+C1 through-cycle EPS x own normal PE     46.4               75.0  43.1          37.5       37.9           28.5   59.4   41.2
A1+C2 share of that                         46.4               35.2  44.0          38.1       46.0           14.6   76.1   48.5
A1+D1 sector state                          40.6               26.8  48.1          34.5       47.8           14.9   84.1   46.8
A1+D2 state change                          40.8               35.2  42.3          36.5       43.7           14.3   79.2   48.9
A1+E1 ROE and margin vs own avg             45.7               32.3  46.3          37.2       49.3           14.9   82.0   47.6
A1+U1 upswing + EPS boom                    41.4               35.2  42.3          36.5       44.7           15.0   87.6   48.2

miss by date
date                                     2017-09-01  2018-09-01  2019-09-01  2020-03-31  2020-09-01  2021-09-01
A0 price unchanged                             20.1        39.3        31.4       108.1        56.9        14.6
A1 today's multiple x forecast EPS             24.1        40.8        45.9        82.5        47.9        21.5
A2 engine as is                                66.7        64.0        89.8        97.4        96.4        78.8
A1+B1 P/B to avg-ROE level                     42.5        49.8        83.1        86.6        65.5        75.2
A1+B2 share of that                            24.1        40.8        49.6        78.1        45.9        23.7
A1+C1 through-cycle EPS x own normal PE        24.1        73.3        81.9        48.5        39.6        32.4
A1+C2 share of that                            24.1        41.8        45.5        79.4        47.1        22.8
A1+D1 sector state                             25.2        39.6        49.8        82.5        52.9        33.5
A1+D2 state change                             24.1        43.5        45.2        82.5        44.0        22.2
A1+E1 ROE and margin vs own avg                24.1        41.2        48.4        80.9        49.0        22.1
A1+U1 upswing + EPS boom                       24.1        41.6        45.0        82.5        45.0        21.5

```
## 5. Lead and lag
```
rank correlation of the year's EPS change with the stock's quarterly return over the market. k=0 is the quarter ending 1 June, just after the fiscal year; k=-4..-1 fall inside the year or just before
k                    -5    -4    -3    -2    -1     0     1     2     3     4     5     6
CONTROL            0.09  0.12  0.20  0.21  0.16  0.14  0.04 -0.05 -0.05  0.01 -0.06 -0.05
Defence            0.15 -0.29  0.00  0.19  0.43  0.48  0.35 -0.35 -0.29 -0.41  0.23  0.27
MFI/small finance   NaN   NaN   NaN   NaN   NaN   NaN   NaN   NaN   NaN   NaN   NaN   NaN
NBFC               0.01  0.11 -0.03  0.01  0.18  0.26  0.06 -0.12 -0.03  0.01 -0.04  0.04
Other metals       0.24  0.45  0.15 -0.42  0.62 -0.13 -0.15  0.11 -0.12 -0.31 -0.05  0.23
PSU banks         -0.28 -0.41  0.38 -0.08  0.31  0.10 -0.24  0.01 -0.02 -0.17  0.07 -0.08
Private banks     -0.17 -0.07  0.05  0.10  0.14 -0.03 -0.01  0.06  0.03  0.08  0.23 -0.20
Steel              0.10  0.29  0.30  0.00  0.34 -0.24  0.09 -0.17 -0.19 -0.16 -0.38 -0.03
Sugar             -0.43 -0.21 -0.17  0.39  0.42  0.14  0.21 -0.40 -0.49 -0.28  0.21  0.15
ALL CYCLES        -0.02  0.02  0.12  0.02  0.32  0.08  0.00 -0.06 -0.12 -0.12 -0.00 -0.00
                             n                                pe                            pe_avg                                 pb                      next_yr_vs_mkt                     
b                 ROE near low middle ROE near high ROE near low middle ROE near high ROE near low  middle ROE near high ROE near low middle ROE near high   ROE near low middle ROE near high
cy                                                                                                                                                                                            
CONTROL                   2155    847          1463        28.99  25.46         20.62        19.32   25.75         27.90         3.07   3.07          3.39           0.02  -0.01         -0.00
Defence                      2     12            28        55.26  18.79         13.95        50.07   19.43         19.16         4.62   3.38          2.72           0.82   0.13          0.04
MFI/small finance            2      8             4        22.45  41.71         17.33        17.48   38.48         20.31         2.83   5.98          3.45          -0.02  -0.23         -0.42
NBFC                       140     43           110        23.26  15.12         12.55        12.11   14.61         15.46         1.32   2.37          2.41          -0.05  -0.11         -0.09
Other metals                 4     34            41        10.96   9.98          7.50         9.14    9.36         15.20         1.11   1.06          1.23          -0.01   0.02         -0.07
PSU banks                   32     23            24         9.49  25.22          9.64         4.39  112.60          7.37         0.45   0.55          0.44          -0.03  -0.15         -0.09
Private banks               87     29             9        23.92  32.03         31.21        15.44   27.69         32.12         1.64   2.44          1.96          -0.12  -0.10         -0.09
Steel                       18     39            90        21.84  13.46          8.11        17.66   14.72         17.91         1.81   0.60          1.18           0.19   0.18          0.01
Sugar                       12     22            29        11.08  10.57         10.61         5.90   11.88         16.75         1.16   1.36          1.30           0.36   0.26          0.20
/usr/local/lib/python3.13/site-packages/pandas/core/arraylike.py:402: RuntimeWarning: invalid value encountered in log
  result = getattr(ufunc, method)(*inputs, **kwargs)

WITH HINDSIGHT on next year's EPS (description, not a forecast): median P/E change and return over market
                                n  pe_chg    ex
grp     st        feb                          
control HARD_EXIT EPS falls   659    0.25 -0.05
                  EPS 0-15%   403   -0.08  0.02
                  EPS >15%    717   -0.39  0.06
        upswing   EPS falls   967    0.32 -0.07
                  EPS 0-15%   584    0.01  0.02
                  EPS >15%   1479   -0.28  0.11
cycles  HARD_EXIT EPS falls   141    0.27 -0.05
                  EPS 0-15%    70   -0.17  0.04
                  EPS >15%    189   -0.32  0.06
        upswing   EPS falls   150    0.28 -0.16
                  EPS 0-15%    67    0.02  0.01
                  EPS >15%    257   -0.40  0.05

KNOWN AT THE DATE: state x last EPS growth
                      n  pe_chg    ex
grp     cell                         
control /boom       155   -0.25 -0.18
        /fall       150   -0.36 -0.08
        /flat       173   -0.42 -0.28
        exit/boom   998   -0.07 -0.01
        exit/fall   678   -0.11  0.02
        exit/flat   634   -0.05 -0.00
        trim/boom    86   -0.20 -0.03
        trim/fall    67   -0.17 -0.02
        trim/flat    50   -0.14 -0.00
        up/boom    1539   -0.04  0.01
        up/fall    1335   -0.05  0.03
        up/flat     984   -0.03  0.03
cycles  /boom         0     NaN   NaN
        /fall         1   -0.47  0.04
        /flat         2     NaN -0.02
        exit/boom   232   -0.09  0.01
        exit/fall   155   -0.01  0.06
        exit/flat   162   -0.11 -0.11
        trim/boom    18   -0.14  0.05
        trim/fall    16   -0.15 -0.05
        trim/flat    14   -0.13  0.15
        up/boom     244   -0.13 -0.09
        up/fall     218   -0.11  0.03
        up/flat     184   -0.10 -0.06

state -> next-year return over market, by group
                        median                                         count                                 
state             CLEAN_STAGE2 HARD_EXIT SOFT_TRIM_50% START_v3 CLEAN_STAGE2 HARD_EXIT SOFT_TRIM_50% START_v3
cyc                                                                                                          
Defence                  -0.03     -0.00           NaN    -0.02         42.0      17.0           NaN      3.0
MFI/small finance        -0.31     -0.29          0.33      NaN          7.0      11.0           1.0      0.0
NBFC                     -0.10     -0.01         -0.05    -0.22        198.0     177.0          31.0     18.0
Other metals             -0.00      0.01          0.05      NaN         64.0      49.0           4.0      NaN
PSU banks                -0.22     -0.05           NaN    -0.25         40.0      65.0           NaN      4.0
Private banks            -0.12      0.01           NaN    -0.03         69.0     129.0           NaN      7.0
Steel                     0.16     -0.02          0.27    -0.04        123.0      65.0          10.0      6.0
Sugar                    -0.11      0.18         -0.16     0.59         63.0      36.0           2.0      2.0

per fiscal year (columns), quarter offset k (rows; k=0 ends 1 June after year end)
    2016  2017  2018  2019  2020  2021  2022
-4   NaN   NaN -0.27 -0.01  0.13  0.19  0.30
-3   NaN   NaN  0.28  0.07  0.21 -0.09  0.13
-2   NaN   NaN  0.09  0.02  0.25 -0.08 -0.07
-1   NaN -0.01  0.50  0.05  0.17  0.33  0.45
 0   NaN -0.28  0.06  0.04  0.03  0.14 -0.02
 1   NaN  0.17 -0.02 -0.23  0.33 -0.12 -0.07
 2   NaN  0.18 -0.23 -0.05 -0.12  0.08   NaN
 3  0.18 -0.28 -0.20 -0.15 -0.20  0.11   NaN
 4  0.26 -0.27 -0.21  0.04  0.02 -0.29   NaN

turning points, median company: P/B low and high dates against published annual EPS index
Defence            n=1 P/B high 2017-12-01 vs reported-ROE high 2019-06-01 (P/B leads by 6q) | P/B low 2020-06-01 vs reported-ROE low 2018-06-01 (leads by -8q)
Steel              n=9 P/B high 2018-03-01 vs reported-ROE high 2019-06-01 (P/B leads by 3q) | P/B low 2020-06-01 vs reported-ROE low 2019-12-01 (leads by -2q)
Other metals       n=5 P/B high 2017-12-01 vs reported-ROE high 2018-06-01 (P/B leads by 1q) | P/B low 2020-06-01 vs reported-ROE low 2020-09-01 (leads by 1q)
Sugar              n=5 P/B high 2017-06-01 vs reported-ROE high 2017-06-01 (P/B leads by 1q) | P/B low 2020-06-01 vs reported-ROE low 2019-06-01 (leads by -1q)
PSU banks          n=5 P/B high 2017-12-01 vs reported-ROE high 2017-06-01 (P/B leads by -2q) | P/B low 2020-06-01 vs reported-ROE low 2018-06-01 (leads by -8q)
Private banks      n=11 P/B high 2018-09-01 vs reported-ROE high 2016-12-01 (P/B leads by -3q) | P/B low 2020-06-01 vs reported-ROE low 2019-09-01 (leads by -4q)
NBFC               n=17 P/B high 2017-12-01 vs reported-ROE high 2018-06-01 (P/B leads by 1q) | P/B low 2020-06-01 vs reported-ROE low 2021-06-01 (leads by 3q)
MFI/small finance  n=1 P/B high 2018-09-01 vs reported-ROE high 2020-06-01 (P/B leads by 7q) | P/B low 2020-06-01 vs reported-ROE low 2021-06-01 (leads by 4q)

```
## 6. Frozen formula check and band
```
                n  frozen  price unchanged  engine  bias  in band
set     h                                                        
control 0.5  1588    23.4             22.6    61.2   2.5     81.4
        1.0  1589    39.5             39.1    74.8   5.6     81.7
        2.0  1144    65.8             69.5    93.3   7.0     82.5
        3.0   635    65.0             59.1    94.5  -9.4     81.9
cycles  0.5   324    24.0             22.5    69.2   2.8     79.9
        1.0   324    41.7             38.1    84.2   6.5     79.9
        2.0   244    72.9             77.2    90.1   7.3     79.9
        3.0   136    75.1             73.7    92.7 -24.6     80.1

1y, cycle names, by state: median miss, engine's cut to the multiple (m_base/m0-1)
                 n  engine  frozen  price unch  engine cut %  engine bias
st_state                                                                 
CLEAN_STAGE2    82    71.2    47.9        33.3         -16.8         47.6
HARD_EXIT      212    90.9    45.0        47.9         -20.5         39.5
SOFT_TRIM_50%   29    89.6    19.3         8.7         -27.2         26.9

one width 0.5 rows 324 sd all-cycle 0.329 | held-out cover 0.793 width 0.42 | other agent's table covers 0.769 | by date {'1709': 0.86, '1809': 0.79, '1909': 0.82, '2003': 0.67, '2009': 0.71, '2109': 0.88}
one width 1 rows 324 sd all-cycle 0.527 | held-out cover 0.784 width 0.68 | other agent's table covers 0.753 | by date {'1709': 0.84, '1809': 0.79, '1909': 0.73, '2003': 0.52, '2009': 0.82, '2109': 0.92}
one width 2 rows 244 sd all-cycle 0.788 | held-out cover 0.799 width 1.01 | other agent's table covers 0.766 | by date {'1709': 0.82, '1809': 0.73, '1909': 0.86, '2003': 0.67, '2009': 0.91}
one width 3 rows 136 sd all-cycle 0.896 | held-out cover 0.801 width 1.16 | other agent's table covers 0.699 | by date {'1709': 0.61, '1809': 0.92, '1909': 0.86}
cap scaled 0.5 rows 324 sd all-cycle 0.352 | held-out cover 0.793 width 0.45 | other agent's table covers 0.769 | by date {'1709': 0.89, '1809': 0.75, '1909': 0.82, '2003': 0.71, '2009': 0.68, '2109': 0.89}
cap scaled 1 rows 324 sd all-cycle 0.587 | held-out cover 0.784 width 0.72 | other agent's table covers 0.753 | by date {'1709': 0.84, '1809': 0.79, '1909': 0.75, '2003': 0.5, '2009': 0.84, '2109': 0.91}
cap scaled 2 rows 244 sd all-cycle 0.824 | held-out cover 0.799 width 1.02 | other agent's table covers 0.766 | by date {'1709': 0.8, '1809': 0.67, '1909': 0.95, '2003': 0.71, '2009': 0.88}
cap scaled 3 rows 136 sd all-cycle 0.969 | held-out cover 0.794 width 1.15 | other agent's table covers 0.699 | by date {'1709': 0.57, '1809': 0.88, '1909': 0.93}

```
## 7. Time march, group medians (stock-level rows in march_stocks.csv)
f_ret and mkt are one-year-ahead log returns; f_eps_x = next year's EPS / this year's where positive. State is the most common one in the group.
### Defence
```
         n     pe    pb  pe_avg   roe         state  f_ret   mkt  f_eps_x
date                                                                     
2016-12  1  25.80  3.73   25.55  0.14  CLEAN_STAGE2   0.35  0.26     1.22
2017-03  1  27.18  3.93   26.91  0.14  CLEAN_STAGE2   0.11  0.18     1.22
2017-06  1  25.27  4.98   30.53  0.20  CLEAN_STAGE2  -0.32  0.04     0.95
2017-09  1  27.81  5.48   33.60  0.20  CLEAN_STAGE2  -0.42 -0.01     0.95
2017-12  2  72.67  6.31   79.24  0.13  CLEAN_STAGE2  -0.69 -0.27     0.95
2018-03  2  75.57  6.13   81.93  0.13     HARD_EXIT  -0.57 -0.34     0.95
2018-06  3  19.46  3.72   20.81  0.18     HARD_EXIT  -0.33 -0.18     1.24
2018-09  2  17.15  3.29   18.77  0.19     HARD_EXIT  -0.21 -0.32     1.24
2018-12  1  14.16  2.53   15.15  0.18     HARD_EXIT   0.21 -0.08     1.32
2019-03  1  14.03  2.50   15.01  0.18     HARD_EXIT  -0.11 -0.11     1.32
2019-06  3  10.60  1.97   11.47  0.19      START_v3  -0.48 -0.45      NaN
2019-09  3  13.29  1.47   15.61  0.14  CLEAN_STAGE2   0.03  0.02     1.32
2019-12  3  13.32  2.33   15.64  0.14  CLEAN_STAGE2  -0.08  0.07     1.32
2020-03  4   9.70  1.79   10.68  0.17     HARD_EXIT   0.36  0.24     1.28
2020-06  4   8.46  1.55    9.36  0.17     HARD_EXIT   0.56  0.63     1.24
2020-09  6  12.41  2.45   19.03  0.18  CLEAN_STAGE2   0.11  0.45     1.01
2020-12  6  11.98  2.40   19.04  0.18  CLEAN_STAGE2   0.29  0.37     1.01
2021-03  6  13.24  3.03   21.05  0.18  CLEAN_STAGE2   0.17  0.19     1.01
2021-06  6  16.40  2.64   19.11  0.17  CLEAN_STAGE2   0.42  0.04     0.94
2021-09  6  17.37  3.08   19.59  0.15  CLEAN_STAGE2   0.48  0.03     1.10
2021-12  7  18.64  3.22   22.43  0.15  CLEAN_STAGE2    NaN   NaN      NaN
2022-03  8  20.15  3.88   24.14  0.15     HARD_EXIT    NaN   NaN      NaN
2022-06  8  18.50  3.92   23.09  0.15  CLEAN_STAGE2    NaN   NaN      NaN
2022-09  8  21.09  5.03   28.61  0.15  CLEAN_STAGE2    NaN   NaN      NaN
```
### Steel
```
          n     pe    pb  pe_avg   roe          state  f_ret   mkt  f_eps_x
date                                                                       
2016-12   6  41.85  0.70   19.43 -0.01   CLEAN_STAGE2   0.59  0.26     5.32
2017-03   8  15.98  0.83   17.59 -0.01   CLEAN_STAGE2   0.64  0.18     2.28
2017-06  10  19.65  0.72   16.24  0.01  SOFT_TRIM_50%   0.31  0.04     1.67
2017-09  10  25.25  1.08   27.72  0.01   CLEAN_STAGE2   0.11 -0.01     1.67
2017-12  10  30.85  1.18   27.00  0.01   CLEAN_STAGE2  -0.27 -0.27     1.67
2018-03  13  32.06  1.26   25.18  0.01   CLEAN_STAGE2  -0.53 -0.34     1.65
2018-06  12  11.85  0.96   24.96  0.06      HARD_EXIT  -0.26 -0.18     1.11
2018-09  11   9.16  1.06   29.85  0.07      HARD_EXIT  -0.55 -0.32     1.00
2018-12  11   5.24  0.87   28.22  0.07      HARD_EXIT  -0.21 -0.08     0.94
2019-03  10   4.99  0.90   28.21  0.06      HARD_EXIT  -0.17 -0.11     0.87
2019-06   9   7.44  0.77   19.01  0.06      HARD_EXIT  -0.58 -0.45     0.34
2019-09   6   5.48  0.43   14.95  0.06      HARD_EXIT   0.10  0.02     0.78
2019-12   6   5.81  0.61   17.66  0.06       START_v3   0.03  0.07     0.78
2020-03   9   5.57  0.57   16.07  0.12   CLEAN_STAGE2   0.60  0.24     0.66
2020-06   6   4.28  0.44   13.68  0.09      HARD_EXIT   1.07  0.63     1.06
2020-09  11   7.33  0.77   11.57  0.07   CLEAN_STAGE2   0.64  0.45     1.58
2020-12  10   8.96  0.99   15.05  0.07   CLEAN_STAGE2   0.60  0.37     1.96
2021-03  15  13.57  1.23   14.34  0.07   CLEAN_STAGE2   0.53  0.19     1.19
2021-06  15  10.81  1.41   16.80  0.13   CLEAN_STAGE2   0.22  0.04     2.15
2021-09  16  13.23  1.91   19.09  0.13   CLEAN_STAGE2   0.06  0.03     2.05
2021-12  16  14.65  1.78   20.09  0.13      HARD_EXIT    NaN   NaN      NaN
2022-03  16  15.57  1.92   21.79  0.13   CLEAN_STAGE2    NaN   NaN      NaN
2022-06  15   5.37  1.26   10.82  0.19      HARD_EXIT    NaN   NaN      NaN
2022-09  15   6.75  1.32   12.37  0.19   CLEAN_STAGE2    NaN   NaN      NaN
```
### Other metals
```
         n     pe    pb  pe_avg   roe          state  f_ret   mkt  f_eps_x
date                                                                      
2016-12  6  13.03  1.14   12.28  0.07   CLEAN_STAGE2   0.29  0.26     1.21
2017-03  5  17.99  1.57   12.69  0.05   CLEAN_STAGE2   0.24  0.18     2.25
2017-06  5  11.95  1.19   15.90  0.11  SOFT_TRIM_50%   0.12  0.04     1.50
2017-09  6  16.06  1.55   21.02  0.10   CLEAN_STAGE2   0.01 -0.01     1.73
2017-12  6  21.60  2.17   27.40  0.10   CLEAN_STAGE2  -0.35 -0.27     1.73
2018-03  6  17.98  2.29   31.90  0.11   CLEAN_STAGE2  -0.55 -0.34     1.45
2018-06  6   9.63  1.69   17.76  0.16      HARD_EXIT  -0.30 -0.18     0.88
2018-09  6   8.56  1.59   15.86  0.16      HARD_EXIT  -0.44 -0.32     0.88
2018-12  6   7.55  1.21   13.31  0.16      HARD_EXIT  -0.21 -0.08     0.88
2019-03  5   6.43  1.00    9.70  0.15      HARD_EXIT  -0.17 -0.11     1.02
2019-06  5   8.05  0.91    9.64  0.16      HARD_EXIT  -0.35 -0.45     0.67
2019-09  5   6.75  0.75    7.29  0.16      HARD_EXIT   0.16  0.02     0.67
2019-12  5   7.46  0.93    8.60  0.16      HARD_EXIT  -0.06  0.07     0.67
2020-03  5   6.00  0.82    7.92  0.16      HARD_EXIT   0.47  0.24     0.62
2020-06  5   5.67  0.73    7.15  0.16      HARD_EXIT   0.89  0.63     0.73
2020-09  7   9.59  0.89    8.22  0.07   CLEAN_STAGE2   0.70  0.45     1.48
2020-12  7  10.96  0.92    8.50  0.07   CLEAN_STAGE2   0.54  0.37     1.48
2021-03  7  12.53  1.29    9.79  0.07   CLEAN_STAGE2   0.11  0.19     1.28
2021-06  7  11.30  1.55   12.25  0.09   CLEAN_STAGE2  -0.05  0.04     1.54
2021-09  8  14.76  1.51   12.61  0.10   CLEAN_STAGE2  -0.02  0.03     1.54
2021-12  7  11.94  1.39   12.25  0.10   CLEAN_STAGE2    NaN   NaN      NaN
2022-03  6  11.45  1.58   10.04  0.11      HARD_EXIT    NaN   NaN      NaN
2022-06  6   7.36  1.40    9.24  0.19      HARD_EXIT    NaN   NaN      NaN
2022-09  6   7.27  1.42   10.87  0.19      HARD_EXIT    NaN   NaN      NaN
```
### Sugar
```
          n     pe    pb  pe_avg   roe         state  f_ret   mkt  f_eps_x
date                                                                      
2016-12   6  26.35  2.52   40.70  0.04  CLEAN_STAGE2   0.38  0.26     8.00
2017-03   6  43.73  3.02   33.27  0.04  CLEAN_STAGE2  -0.04  0.18     8.00
2017-06   6   6.57  2.41   24.26  0.26  CLEAN_STAGE2  -0.53  0.04     0.57
2017-09   6   8.86  2.94   27.66  0.26  CLEAN_STAGE2  -0.84 -0.01     0.57
2017-12   6   8.43  2.62   30.45  0.26  CLEAN_STAGE2  -0.55 -0.27     0.57
2018-03   7   6.00  1.69   23.83  0.26     HARD_EXIT  -0.39 -0.34     0.57
2018-06   6   7.11  1.19   12.39  0.15  CLEAN_STAGE2   0.15 -0.18     1.30
2018-09   4   6.02  1.00   11.13  0.16     HARD_EXIT   0.26 -0.32     1.30
2018-12   6   8.68  1.21   12.88  0.15  CLEAN_STAGE2  -0.06 -0.08     1.30
2019-03   4  11.90  1.54   15.32  0.14     HARD_EXIT  -0.19 -0.11     1.65
2019-06   5   7.25  1.22   11.88  0.19     HARD_EXIT  -0.57 -0.45      NaN
2019-09   3   6.37  1.21   11.46  0.19     HARD_EXIT   0.27  0.02     1.61
2019-12   3   7.37  1.39   13.22  0.19  CLEAN_STAGE2   0.15  0.07     1.61
2020-03   4   6.54  1.28   10.54  0.20  CLEAN_STAGE2   0.21  0.24     1.24
2020-06   4   4.18  0.82    8.30  0.20     HARD_EXIT   1.14  0.63     2.33
2020-09   6   5.20  1.14    8.95  0.16  CLEAN_STAGE2   0.89  0.45     0.96
2020-12   4   6.43  1.23    9.35  0.20  CLEAN_STAGE2   0.68  0.37     1.01
2021-03   6   6.46  1.16   11.04  0.16     HARD_EXIT   0.91  0.19     0.96
2021-06   6  11.05  1.76   16.90  0.16  CLEAN_STAGE2   0.48  0.04     1.16
2021-09   8  14.53  1.34   10.17  0.15  CLEAN_STAGE2   0.29  0.03     1.70
2021-12   6  15.25  2.15   14.33  0.16     HARD_EXIT    NaN   NaN      NaN
2022-03   9  15.48  1.45   10.91  0.13     HARD_EXIT    NaN   NaN      NaN
2022-06  10  11.44  1.16   10.65  0.10     HARD_EXIT    NaN   NaN      NaN
2022-09   6  11.25  2.72   13.06  0.22  CLEAN_STAGE2    NaN   NaN      NaN
```
### PSU banks
```
         n     pe    pb  pe_avg   roe         state  f_ret   mkt  f_eps_x
date                                                                     
2016-12  4  16.22  0.68   49.66 -0.08  CLEAN_STAGE2   0.21  0.26     1.93
2017-03  4  18.45  0.74   48.57 -0.08      START_v3  -0.07  0.18     1.93
2017-06  6  15.42  0.76   35.74  0.04  CLEAN_STAGE2  -0.32  0.04    -2.37
2017-09  5  16.21  0.74   56.11  0.04     HARD_EXIT  -0.18 -0.01    -1.64
2017-12  5  18.92  0.90   66.51  0.04  CLEAN_STAGE2  -0.54 -0.27    -1.64
2018-03  6  15.58  0.57   42.61  0.03     HARD_EXIT  -0.34 -0.34    -1.64
2018-06  6  14.36  0.55   13.01 -0.07     HARD_EXIT  -0.01 -0.18     1.29
2018-09  5  13.69  0.59   12.69 -0.04     HARD_EXIT  -0.31 -0.32     1.29
2018-12  5   9.27  0.50    8.77 -0.04     HARD_EXIT  -0.08 -0.08     1.29
2019-03  5   9.40  0.48    8.57 -0.04     HARD_EXIT  -0.48 -0.11     1.29
2019-06  6  32.75  0.68   11.71  0.02  CLEAN_STAGE2  -1.20 -0.45      NaN
2019-09  5  23.77  0.49    8.47  0.02     HARD_EXIT  -0.72  0.02    -0.75
2019-12  5  20.76  0.52    5.46  0.02     HARD_EXIT  -0.67  0.07    -0.75
2020-03  5  13.66  0.33    3.14  0.02     HARD_EXIT   0.11  0.24    -0.75
2020-06  5   7.45  0.19    1.85  0.02     HARD_EXIT   0.73  0.63    -1.99
2020-09  6  22.10  0.29   72.25  0.01     HARD_EXIT   0.42  0.45     1.73
2020-12  6  21.74  0.30   75.78  0.01  CLEAN_STAGE2   0.48  0.37     1.73
2021-03  6  38.96  0.43  126.62  0.01  CLEAN_STAGE2   0.10  0.19     1.73
2021-06  7  26.99  0.50   59.76  0.02  CLEAN_STAGE2   0.04  0.04     1.92
2021-09  7  12.01  0.44   57.05  0.05     HARD_EXIT   0.00  0.03     1.68
2021-12  6  13.29  0.49   63.35  0.05     HARD_EXIT    NaN   NaN      NaN
2022-03  6  13.38  0.50   77.87  0.05     HARD_EXIT    NaN   NaN      NaN
2022-06  7   6.60  0.53   23.81  0.08     HARD_EXIT    NaN   NaN      NaN
2022-09  7   8.62  0.61   24.63  0.08      START_v3    NaN   NaN      NaN
```
### Private banks
```
          n     pe    pb  pe_avg   roe         state  f_ret   mkt  f_eps_x
date                                                                      
2016-12   7  15.75  1.78   14.31  0.12  CLEAN_STAGE2   0.28  0.26     1.05
2017-03   7  17.59  2.26   16.69  0.12      START_v3   0.14  0.18     1.05
2017-06   8  27.30  2.33   19.98  0.11  CLEAN_STAGE2   0.07  0.04     1.14
2017-09   9  23.58  2.38   21.37  0.12     HARD_EXIT   0.14 -0.01     0.95
2017-12   9  25.31  2.40   22.02  0.12  CLEAN_STAGE2  -0.02 -0.27     0.95
2018-03   9  23.22  2.25   21.19  0.12     HARD_EXIT   0.10 -0.34     0.95
2018-06  11  28.18  2.22   22.00  0.09     HARD_EXIT   0.13 -0.18     1.22
2018-09  11  30.14  2.64   25.57  0.09     HARD_EXIT  -0.09 -0.32     1.15
2018-12  11  28.38  2.54   23.37  0.09     HARD_EXIT   0.17 -0.08     1.15
2019-03  11  26.86  2.88   24.47  0.09     HARD_EXIT  -0.12 -0.11     1.15
2019-06  11  34.20  3.07   28.75  0.10  CLEAN_STAGE2  -0.72 -0.45     1.09
2019-09  11  25.48  2.52   24.92  0.10     HARD_EXIT  -0.31  0.02     1.11
2019-12  11  28.65  2.81   27.87  0.10     HARD_EXIT  -0.21  0.07     1.11
2020-03  11  23.16  2.49   25.38  0.10     HARD_EXIT   0.03  0.24     1.11
2020-06  11  14.59  0.79   13.62  0.09     HARD_EXIT   0.67  0.63     1.11
2020-09  11  20.88  1.26   13.96  0.09     HARD_EXIT   0.22  0.45     1.24
2020-12  11  28.77  1.71   19.24  0.09  CLEAN_STAGE2   0.09  0.37     1.24
2021-03  11  25.56  2.12   17.09  0.09  CLEAN_STAGE2  -0.14  0.19     1.24
2021-06  12  25.65  1.83   15.71  0.07  CLEAN_STAGE2  -0.09  0.04     1.21
2021-09  12  26.62  1.56   14.56  0.07     HARD_EXIT   0.12  0.03     1.24
2021-12  12  25.09  1.49   13.43  0.07     HARD_EXIT    NaN   NaN      NaN
2022-03  13  27.94  1.58   12.75  0.07     HARD_EXIT    NaN   NaN      NaN
2022-06  14  15.53  1.29   12.56  0.09     HARD_EXIT    NaN   NaN      NaN
2022-09  13  18.24  1.47   16.13  0.09      START_v3    NaN   NaN      NaN
```
### NBFC
```
          n     pe    pb  pe_avg   roe          state  f_ret   mkt  f_eps_x
date                                                                       
2016-12  18  16.78  2.17   15.93  0.15      HARD_EXIT   0.42  0.26     1.21
2017-03  16  17.63  2.61   16.91  0.15   CLEAN_STAGE2   0.35  0.18     1.22
2017-06  17  18.46  2.52   18.08  0.18   CLEAN_STAGE2   0.28  0.04     1.19
2017-09  20  20.55  2.96   20.64  0.17   CLEAN_STAGE2  -0.03 -0.01     1.18
2017-12  23  24.55  2.70   23.53  0.13   CLEAN_STAGE2  -0.25 -0.27     1.20
2018-03  22  25.50  3.35   23.87  0.17      HARD_EXIT  -0.35 -0.34     1.18
2018-06  21  18.01  3.03   18.86  0.14      HARD_EXIT  -0.30 -0.18     1.13
2018-09  19  15.97  2.57   16.62  0.14      HARD_EXIT  -0.42 -0.32     1.15
2018-12  19  12.56  2.13   13.79  0.14      HARD_EXIT  -0.03 -0.08     1.17
2019-03  19  14.94  1.89   14.42  0.14      HARD_EXIT  -0.11 -0.11     1.20
2019-06  20  12.54  1.95   14.48  0.17   CLEAN_STAGE2  -0.72 -0.45     1.19
2019-09  18  11.12  1.42   12.12  0.16      HARD_EXIT  -0.26  0.02     0.98
2019-12  18  12.65  1.91   14.38  0.17       START_v3  -0.15  0.07     0.97
2020-03  22  13.82  1.48   12.39  0.16   CLEAN_STAGE2   0.16  0.24     0.96
2020-06  18   7.43  0.74    6.02  0.16      HARD_EXIT   0.85  0.63     1.15
2020-09  23  13.14  0.90    8.76  0.14      HARD_EXIT   0.45  0.45     1.10
2020-12  22  16.55  1.28    9.99  0.14   CLEAN_STAGE2   0.24  0.37     1.10
2021-03  29  18.33  1.54   13.56  0.11   CLEAN_STAGE2   0.00  0.19     1.01
2021-06  29  19.23  1.71   14.40  0.10   CLEAN_STAGE2  -0.03  0.04     1.18
2021-09  31  17.01  1.69   14.66  0.10  SOFT_TRIM_50%  -0.03  0.03     1.15
2021-12  33  19.15  1.60   13.80  0.10      HARD_EXIT    NaN   NaN      NaN
2022-03  31  21.50  1.95   14.55  0.10      HARD_EXIT    NaN   NaN      NaN
2022-06  28  18.07  1.53   11.85  0.11      HARD_EXIT    NaN   NaN      NaN
2022-09  27  17.92  1.91   13.65  0.11       START_v3    NaN   NaN      NaN
```
### MFI/small finance
```
         n      pe    pb  pe_avg   roe         state  f_ret   mkt  f_eps_x
date                                                                      
2018-06  1   41.71  5.98   37.71  0.14     HARD_EXIT   0.23 -0.18     1.45
2018-09  1   61.60  8.84   55.69  0.14     HARD_EXIT  -0.39 -0.32     1.45
2018-12  1   42.88  6.15   38.76  0.14     HARD_EXIT   0.18 -0.08     1.45
2019-03  1   42.56  6.11   38.48  0.14     HARD_EXIT  -0.22 -0.11     1.45
2019-06  1   36.17  6.30   38.76  0.17  CLEAN_STAGE2  -1.00 -0.45     1.15
2019-09  1   28.70  5.00   30.77  0.17     HARD_EXIT  -0.43  0.02     1.15
2019-12  1   35.53  6.19   38.08  0.17     HARD_EXIT  -0.46  0.07     1.15
2020-03  1   23.44  4.08   25.12  0.17     HARD_EXIT  -0.11  0.24     1.15
2020-06  1   11.62  2.31   13.61  0.20     HARD_EXIT   0.34  0.63     0.73
2020-09  2   23.63  3.52   24.22  0.16     HARD_EXIT  -0.05  0.45     0.55
2020-12  2   26.84  4.04   27.62  0.16  CLEAN_STAGE2  -0.38  0.37     0.55
2021-03  2   23.89  3.63   24.70  0.16  CLEAN_STAGE2  -0.01  0.19     0.55
2021-06  2   47.60  2.71   21.91  0.08  CLEAN_STAGE2   0.30  0.04     1.34
2021-09  2   51.18  2.77   22.86  0.08     HARD_EXIT   0.16  0.03     1.34
2021-12  3   58.46  2.52   21.16  0.06     HARD_EXIT    NaN   NaN      NaN
2022-03  2   54.74  2.96   24.47  0.08     HARD_EXIT    NaN   NaN      NaN
2022-06  2  232.60  3.52   31.94  0.05     HARD_EXIT    NaN   NaN      NaN
2022-09  3   44.05  3.73   37.58  0.08      START_v3    NaN   NaN      NaN
```
