# ENV-02: Aerosol Optical Depth vs. Relative Humidity Research Dashboard

**Student:** Roel Jr. R. Jerusalem (`TUPM-26-1131`)  
**Course:** Computer Programming 1 (Engineering Data Analytics Final Project)  
**Pillar & Topic ID:** Pillar 1 — Environmental Engineering (`ENV-02`)

## Overview
This Flask web application extends the Laboratory Activity 10 foundation with an 8-stage Python data pipeline (`analysis/env02_pipeline.py`) analyzing **Aerosol Optical Depth at 550 nm (unitless)** and **Mean Relative Humidity (%)** across matched West African city-day records (`african_region == "West"`).

- **Dataset:** African Cities Air Quality & Weather 2025–2026 (`data/daily_merged.csv`, CC BY 4.0).
- **Outputs:** Cleaned subset (`data/env02_west_africa_cleaned.csv`), summary report (`outputs/tables/env02_pipeline_results.json`), 3 static plots (`outputs/static/`), and 2 playable Plotly animations (`outputs/animations/`).

## Setup & Run Instructions

1. **Create & activate a virtual environment** (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1