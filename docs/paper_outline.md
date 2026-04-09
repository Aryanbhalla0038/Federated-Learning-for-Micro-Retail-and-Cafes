# Paper Outline: From Informal Communication to Retail Forecasts

## Proposed Title

Bridging Informal Business Communication and Forecast-Ready Data: A Practical NLP Pipeline for Micro-Retail Analytics

## Abstract Template

Micro-enterprises often rely on unstructured communication channels rather than POS systems, creating a data bottleneck for predictive analytics. We propose a pipeline that transforms high-noise conversational text into structured demand events and integrates these events into time-series forecasting. The method combines lexical normalization, weakly supervised entity extraction, and event-time reconstruction, followed by model-driven demand projection. Results indicate that informal communication can be converted into forecast-ready datasets with practical utility for inventory planning and peak-hour management.

## Sections

1. Introduction
2. Related Work
3. Data Sources and Noise Taxonomy
4. NLP Extraction Pipeline
5. Event Structuring and Quality Controls
6. Forecasting Methodology
7. Experimental Results
8. Error Analysis
9. Deployment Considerations for Low-Tech Retail
10. Conclusion and Future Work

## Suggested Experiments

- Extraction quality by source type (chat vs ledger vs feedback)
- Forecast error across fast-moving vs slow-moving items
- Robustness under misspellings and multilingual slang
- Ablation: with and without normalization

## Metrics

- Extraction: Precision, Recall, F1
- Forecasting: MAPE, MAE, RMSE
- Operations impact: stockout reduction proxy, waste reduction proxy
