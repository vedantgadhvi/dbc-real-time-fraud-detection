![Databricks](https://img.shields.io/badge/Databricks-Free%20Edition-red)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-PySpark-orange)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Enabled-blue)
![Streaming](https://img.shields.io/badge/Structured%20Streaming-Real--Time-brightgreen)
![Language](https://img.shields.io/badge/Language-Python-yellow)
![Status](https://img.shields.io/badge/Status-Functional-success)

# Databricks Real-Time Fraud Detection Pipeline

A real-time fraud detection pipeline built on Databricks Community Edition using PySpark, Structured Streaming, and Delta Lake. The pipeline simulates transaction streams, enriches them with customer intent and profiles, applies fraud decision logic, and produces analytics-ready results.

---

## Key Features

- Real-time fraud detection using Spark Structured Streaming
- End-to-end pipeline orchestration via a master notebook
- Enrichment using customer profiles, customer intent, and merchant risk
- Delta Lake tables for reliable storage and downstream analytics
- Dashboard and results analysis notebooks for reporting and insights

---

## Tech Stack

- Databricks Free Edition
- Apache Spark (PySpark)
- Structured Streaming
- Delta Lake
- Python

---

## Repository Structure

```text
Fraud_Detection_Pipeline/
│
├── checkpoints/
│
├── 00_Master_Fraud_Pipeline.ipynb
├── 01_Data_Generation.py
├── 02_Customer_Profiles.py
├── 03_Customer_Intent.py
├── 04_Streaming_Fraud_Detection.py
├── 05_Dashboard.py
└── 06_Results_Analysis.py
````
---

## Components Overview

### 00_Master_Fraud_Pipeline.ipynb
Orchestrates the full pipeline by executing each stage in sequence.

### 01_Data_Generation.py
Generates synthetic transaction data for streaming simulation.

### 02_Customer_Profiles.py
Builds customer profile datasets including risk tolerance and behavioral attributes.

### 03_Customer_Intent.py
Creates customer intent signals used to support fraud decision logic.

### 04_Streaming_Fraud_Detection.py
Implements the streaming fraud detection engine:
- ingests transaction stream
- enriches with profiles, intent, and merchant risk
- applies decision logic
- writes results to Delta

### 05_Dashboard.py
Creates aggregated reporting views for monitoring fraud decisions and trends.

### 06_Results_Analysis.py
Performs deeper analysis of outcomes including customer segment and merchant-level insights.

---

## Author

Vedant Gadhavi

---

## License

This project is intended for learning and portfolio demonstration purposes.
