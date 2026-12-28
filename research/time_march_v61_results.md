# Valuation v6.1 Multi-Cap, Multi-Industry PIT Time-March Validation

- **Basket:** 16 diverse NSE stocks (Large/Mid/Small; Compounders, Margin Expanders, Cyclicals, Defence, Auto/Capex, BFSI).
- **PIT Observations:** **31** annual 1Y blind forecasts across `Sep 2021..Sep 2025` (realized 1Y prices through `Dec 2026`).

## 1. Overall 1Y PIT Accuracy (All 16 Stocks)
| Variant | Median 1Y Miss | P95 Tail Blowup | Median Bias | 80% Band Hit Rate |
|---|---:|---:|---:|---:|
| **v6.1 Rich Half Give-Back (no 20× cap)** | **15.3%** | **145.1%** | +12.8% | **96.8%** |
| Old v6.0 Hard Peak-Cap (`1.15× sector_med`) | 15.3% | 145.1% | — | — |
| Historical Anchor Only (old v5 style) | 95.1% | 372.8% | +95.1% | — |
| Price Unchanged (Zero-Param Null) | 13.0% | 107.1% | — | — |

## 2. By Archetype (1Y Median Miss %)
| Archetype | N | v6.1 Rich | Old Hard Cap | Hist Anchor (v5) | Price Unchanged | 80% Band Hit |
|---|---:|---:|---:|---:|---:|---:|
| Auto/Capex | 4 | **13.3%** | 13.3% | 30.6% | 36.6% | 75% |
| BFSI | 6 | **8.9%** | 8.9% | 22.5% | 9.3% | 100% |
| Compounder | 6 | **5.3%** | 5.3% | 58.6% | 4.6% | 100% |
| Cyclical | 5 | **24.2%** | 24.2% | 11.7% | 24.2% | 100% |
| Defence | 4 | **26.9%** | 26.9% | 174.1% | 6.0% | 100% |
| Margin Expander | 4 | **83.1%** | 83.1% | 238.0% | 49.5% | 100% |
| Pharma Turnaround | 2 | **99.4%** | 99.4% | 265.3% | 107.1% | 100% |

## 3. Live Before (v6.0 Hard 20× Cap) vs After (v6.1 Rich Half Give-Back)
| Stock | CMP ₹ | Old v6.0 Track / P50 / Base Mult | New v6.1 Track / P50 / Base Mult | New 80% Band (P10–P90) |
|---|---:|---|---|---|
| `MANORAMA` | ₹1,651 | `COMMODITY` · ₹490 · 20.0× | **`INDUSTRIAL` · ₹1,527 · 32.2×** *(spot 38.0×)* | ₹535 – ₹4,094 (P56) |
| `POWERINDIA` | ₹30,700 | `COMMODITY` · ₹3,361 · 25.8× | **`COMMODITY` · ₹20,753 · 160.7×** *(spot 129.9×)* | ₹9,876 – ₹40,506 (P76) |
| `GVT&D` | ₹4,048 | `COMMODITY` · ₹316 · 32.1× | **`COMMODITY` · ₹1,112 · 119.9×** *(spot 75.8×)* | ₹379 – ₹6,874 (P72) |
| `BALRAMCHIN` | ₹647 | `INDUSTRIAL` · ₹733 · 36.8× | **`INDUSTRIAL` · ₹619 · 31.3×** *(spot 36.8×)* | ₹228 – ₹1,528 (P54) |
| `TATASTEEL` | ₹158 | `COMMODITY` · ₹114 · 15.3× | **`COMMODITY` · ₹127 · 17.1×** *(spot 15.3×)* | ₹63 – ₹410 (P64) |
| `HEROMOTOCO` | ₹5,230 | `INDUSTRIAL` · ₹7,308 · 22.2× | **`INDUSTRIAL` · ₹6,394 · 18.9×** *(spot 22.2×)* | ₹4,076 – ₹9,776 (P25) |
| `BAJFINANCE` | ₹1,075 | `BFSI` · ₹1,206 · 5.5× | **`BFSI` · ₹1,037 · 4.7×** *(spot 5.5×)* | ₹616 – ₹1,668 (P54) |
