# Pronóstico del Tipo de Cambio USD/PEN mediante Ensembles Heterogéneos y Evaluación Económica con Spread Bid-Ask

**Tesis de Maestría en Ciencias de la Computación — UTEC (2025)**

Este repositorio contiene el código refactorizado, el marco experimental y los notebooks de investigación para el pronóstico *one-step-ahead* ($h=1$) del tipo de cambio **USD/PEN**, comparando modelos econométricos, *Machine Learning*, *Deep Learning*, modelos fundacionales de series de tiempo y estrategias de *ensemble* heterogéneo.

A diferencia de evaluaciones puramente estadísticas o simulaciones de compra/venta sobre precio *mid*, la arquitectura incorpora **soporte de primera clase para precios Bid-Ask**:
1. **Evaluación económica realista (Backtest Bid-Ask):** comprar USD se ejecuta al precio **Ask** y vender USD al precio **Bid**, comparando rentabilidad bruta (*mid*) vs. neta (*Bid-Ask*), costo total de spread y análisis de sensibilidad (*breakeven spread*).
2. **Variables exógenas de microestructura Bid-Ask (sin *data leakage*):** generación automática de features rezagados del spread (`bid_ask_spread_abs_lag_1`, `bid_ask_spread_bps_lag_1`, medias móviles y *z-score* de estrés de liquidez) cuando las columnas `PEN_BID` y `PEN_ASK` están presentes.
3. **Arquitectura extensible para objetivos de mediano plazo:** interfaces y métricas ya preparadas para **pronóstico por intervalos/rangos**, **clasificación direccional (sube/baja)** y **nuevos modelos** (ver [`ROADMAP.md`](ROADMAP.md)).

---

## Estructura del Repositorio

```text
Tesis-2025/
├── README.md                              # Documentación principal y guía de uso
├── ROADMAP.md                             # Plan de evolución (Bid-Ask, rangos, dirección, nuevos modelos)
├── pyproject.toml                         # Definición del paquete Python `usdpen_forecast`
├── requirements.txt                       # Dependencias base
├── requirements-models.txt                # Dependencias opcionales (CatBoost, PyTorch, NeuralForecast, etc.)
├── configs/
│   └── experiment.yaml                    # Configuración centralizada (rutas, holdout, features, Bid-Ask)
├── data/
│   ├── raw/                               # Colocar aquí DATA.csv (con PEN y opcionalmente PEN_BID, PEN_ASK)
│   └── processed/
├── outputs/
│   ├── predictions/                       # Predicciones holdout estandarizadas (pred_<Modelo>.csv)
│   ├── oof_predictions/                   # Predicciones Out-of-Fold (train_oof_<Modelo>.csv)
│   ├── figures/                           # Figuras en alta resolución para el paper
│   └── tables/                            # Tablas CSV / LaTeX
├── src/usdpen_forecast/                   # Paquete Python modular y testeado
│   ├── config.py                          # Dataclasses tipadas cargadas desde configs/experiment.yaml
│   ├── data/
│   │   ├── loader.py                      # Carga de DATA.csv, validación Bid-Ask, splits walk-forward/holdout
│   │   └── io.py                          # Exportación uniforme de predicciones, OOF y checkpoints
│   ├── features/
│   │   ├── technical.py                   # GARCH(1,1) con fallback EWMA, RSI y MACD sin leakage
│   │   ├── bid_ask.py                     # Variables exógenas derivadas del spread Bid-Ask sin leakage
│   │   └── pipeline.py                    # FeatureEngineer unificado (macro + técnico + cíclico + Bid-Ask)
│   ├── models/
│   │   ├── base.py                        # BaseForecaster, ForecastResult (punto/rango/dirección) y registro
│   │   ├── arx.py                         # Baseline ARX refactorizado con soporte Bid-Ask e intervalos
│   │   └── neural_formatter.py            # Conversor wide -> long + escalado sin leakage (NeuralForecast)
│   ├── evaluation/
│   │   ├── metrics.py                     # Métricas puntuales (MASE, DA), de rango (PICP, Winkler) y dirección (F1, Brier)
│   │   ├── trading.py                     # Backtester FX compra/venta con Bid-Ask y sensibilidad de spread
│   │   └── ensemble.py                    # Simple Avg, Median, 1/MASE, Top-K, Vote y Ridge Meta-Learner
│   └── visualization/
│       └── paper_plots.py                 # Gráficos de publicación (MASE vs DA, equity Mid vs Bid-Ask)
├── scripts/
│   ├── run_arx_baseline.py                # Ejecuta el baseline ARX completo (OOF + holdout + Bid-Ask)
│   └── run_evaluation.py                  # Evalúa modelos, ensembles y rentabilidad Mid vs Bid-Ask
├── notebooks/                             # Notebooks experimentales originales organizados por categoría
│   ├── 01_baselines/arx_baseline.ipynb
│   ├── 02_ml_deep_learning/{catboost_final,lstm_returns,tide_corrected}.ipynb
│   ├── 03_foundation_models/{timesfm,moirai,chronos2}.ipynb
│   ├── 04_evaluation/ensemble_evaluation_paper.ipynb
│   └── legacy/nbeatsx_h1_colab_export.py
└── tests/                                 # Pruebas unitarias (anti-leakage, Bid-Ask, métricas, ensembles)
```

---

## Instalación Rápida

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Para entrenar modelos pesados (CatBoost, PyTorch, NeuralForecast, modelos fundacionales):
```bash
pip install -r requirements-models.txt
```

---

## Formato de Datos y Soporte Bid-Ask

Coloca tu archivo `DATA.csv` en `data/raw/DATA.csv`.

| Columna | Requerida | Descripción |
| :--- | :---: | :--- |
| `Dates` | Sí | Fecha de negociación (`dd/mm/yyyy` o ISO) |
| `PEN` | Sí* | Tipo de cambio USD/PEN de referencia (*mid* o cierre) |
| `PEN_BID` | Opcional | Precio **Bid** (al que se **vende** USD). También acepta alias `BID`, `Bid`, `Compra` |
| `PEN_ASK` | Opcional | Precio **Ask** (al que se **compra** USD). También acepta alias `ASK`, `Ask`, `Venta` |
| `MXN`, `CLP`, `COBRE`, `MXPE` | Opcional | Exógenas macro/FX (transformadas a log-retornos con `lag_1`) |
| `UST10Y`, `DXY`, `CPI`, `RESERV`, `T_TRADE`, `Tasa_cds` | Opcional | Exógenas de tasas/macro (transformadas a diferencias con `lag_1`) |

*\*Si el archivo trae `PEN_BID` y `PEN_ASK` pero no `PEN`, el cargador calcula automáticamente `PEN = (PEN_BID + PEN_ASK) / 2`.*

### ¿Qué pasa si aún no tengo la serie histórica de Bid-Ask?
El backtester (`FXBidAskBacktester`) permite:
- Usar un **spread sintético configurable en bps** (`trading.fallback_spread_bps` en `configs/experiment.yaml`, por defecto `10 bps`) para cuantificar el impacto inmediato del costo de transacción.
- Ejecutar `spread_sensitivity_analysis` (ej. `0, 5, 10, 15, 20, 30 bps`) para hallar el **spread de equilibrio (*breakeven*)** de cada modelo.
- En cuanto agregues `PEN_BID` y `PEN_ASK` a `DATA.csv`, tanto el backtester como las variables exógenas de spread (`BidAskFeatures`) se activan automáticamente sin cambiar código.

---

## Ejecución

### 1. Ejecutar el baseline ARX refactorizado
```bash
python scripts/run_arx_baseline.py --config configs/experiment.yaml --use-bid-ask-exog
```

### 2. Evaluar modelos, ensembles y backtest Mid vs. Bid-Ask
```bash
python scripts/run_evaluation.py --config configs/experiment.yaml --spread-aware-filter
```

### 3. Ejecutar la suite de pruebas
```bash
pytest -v
```
