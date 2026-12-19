"""PM2.5 air-quality analysis and forecasting.

Stages: ingestion (Selenium + REST collectors) -> ETL (parse, standardise, clean, spatially organise,
store) -> temporal analysis (SciPy, Statsmodels) -> regression with lagged meteorology -> forecasting.
"""

__version__ = "1.0.0"
