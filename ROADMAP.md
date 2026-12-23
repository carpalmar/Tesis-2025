# Roadmap de Evolución — Tesis USD/PEN Forecasting

Este documento detalla la hoja de ruta de mediano plazo sobre la arquitectura ya refactorizada en `src/usdpen_forecast/`.

---

## Fase 1 (Inmediata — Infraestructura ya lista): Integración de Bid-Ask
- [x] Esquema de datos con soporte para `PEN_BID` / `PEN_ASK` (y fallback sintético en bps).
- [x] Variables exógenas de microestructura sin *leakage* (`BidAskFeatures`: spread absoluto, spread en bps, cambio de spread, medias móviles y *z-score* de liquidez).
- [x] Backtester FX compra/venta con ejecución en `Ask` (compra USD) y `Bid` (venta USD), filtro *spread-aware* y análisis de sensibilidad de spread (`FXBidAskBacktester`).
- [ ] **Siguiente paso empírico:** incorporar serie histórica real de `PEN_BID` y `PEN_ASK` (BCRP / Bloomberg / Datatec) en `data/raw/DATA.csv` y ejecutar estudio de ablación:
  - Modelos **sin** exógenas Bid-Ask vs. **con** exógenas Bid-Ask.
  - Comparación de rentabilidad neta con y sin filtro `spread_aware_filter`.

---

## Fase 2 (Mediano Plazo): Pronóstico por Rangos / Intervalos de Confianza
La estructura `ForecastResult` (`y_lower`, `y_upper`, `confidence_level`) y las métricas de calibración (`PICP`, `MPIW`, `winkler_score`, `pinball_loss` en `evaluation/metrics.py`) ya están implementadas.

**Extensiones planificadas:**
1. **Conformal Prediction (Split / Adaptive Conformal Inference — ACI):** envolver cualquier modelo puntual (`ARX`, `CatBoost`, `NBEATSx`, `TimesFM`, `Ensemble`) para producir intervalos adaptativos válidos bajo cambios de régimen de volatilidad FX.
2. **Regresión Cuantílica nativa:** entrenar variantes cuantílicas (`q=0.10, 0.50, 0.90`) en `CatBoost` (pérdida `MultiQuantile`) y modelos fundacionales con salida probabilística (`Chronos-2`, `MOIRAI`).
3. **Regla de trading basada en rangos:** solo abrir posición larga en USD si el límite inferior del rango predicho (o la relación riesgo/retorno del intervalo) supera el costo del spread Bid-Ask.

---

## Fase 3 (Mediano Plazo): Clasificación Direccional (Sube / Baja / Neutral)
`ForecastResult` (`direction_pred`, `prob_up`) y `evaluate_direction` (`accuracy`, `balanced_accuracy`, `precision_up`, `recall_up`, `f1_up`, `brier_score`) ya están listos.

**Extensiones planificadas:**
1. **Clasificación binaria (`Sube` vs `Baja`) y ternaria (`Sube` / `Neutral` / `Baja`):** definir la zona neutral usando el **spread Bid-Ask observado** (un retorno menor al costo del spread se etiqueta como `Neutral / No operar`).
2. **Modelos dedicados:** `CatBoostClassifier`, `LightGBMClassifier`, `LogisticRegression` regularizada y calibración de probabilidades (*Platt / Isotonic*).
3. **Sizing por probabilidad:** asignar posición solo cuando $P(\text{sube}) > \tau$ optimizado en OOF respecto al Sharpe neto post-spread.

---

## Fase 4 (Mediano Plazo): Incorporación de Nuevos Modelos
Todos los nuevos modelos deben heredar de `BaseForecaster` (`src/usdpen_forecast/models/base.py`) y registrarse con `@register_model("Nombre")`.

**Candidatos priorizados:**
- **Tabular / Boosting:** LightGBM, XGBoost (con exógenas Bid-Ask).
- **Deep Learning moderno para series de tiempo:** PatchTST, iTransformer, DLinear (vía `NeuralForecastFormatter`).
- **Modelos Fundacionales actualizados:** TimesFM 2.0, Chronos-Bolt, Toto / Sundial.
- **Meta-learner no lineal / dependiente de régimen:** ponderación dinámica condicionada a volatilidad GARCH y *z-score* del spread Bid-Ask.
