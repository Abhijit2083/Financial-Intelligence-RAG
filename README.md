# Financial-Intelligence-RAG

A Retrieval-Augmented Generation (RAG) system for analyzing SEC filings and earnings call transcripts using Hybrid Search, Cross-Encoder Reranking, and Local LLMs.

---

## Overview

This project enables users to ask financial questions such as:

* What are Amazon's AI investments and risks?
* Compare Amazon and Microsoft AI strategy.
* How optimistic is Nvidia about AI growth?

The system retrieves relevant financial evidence from SEC filings and earnings call transcripts, reranks results using a Cross Encoder, and generates grounded financial analysis using Mistral via Ollama.

---

## Features

### Hybrid Retrieval

* FAISS Vector Search
* BM25 Keyword Search
* Hybrid Ranking

### Query Understanding

* Company Extraction
* Query Classification
* Comparison Detection

### Retrieval Enhancement

* Cross Encoder Reranking
* Context Compression

### Grounded Generation

* Local Mistral LLM (Ollama)
* Source Attribution
* Evidence-Based Responses

### User Interface

* Streamlit Web App
* Response Time Tracking
* Source Transparency

---

## Architecture

User Query

↓

Query Classification

↓

Company Extraction

↓

Hybrid Search (FAISS + BM25)

↓

Cross Encoder Reranking

↓

Context Compression

↓

Mistral (Ollama)

↓

Grounded Financial Analysis

↓

Source Attribution

---

## Technologies Used

* Python
* Streamlit
* FAISS
* BM25
* Sentence Transformers
* Cross Encoder
* Mistral
* Ollama
* SEC Filings
* Earnings Call Transcripts

---

## Installation

```bash
pip install -r requirements.txt
```

Start Ollama:

```bash
ollama serve
```

Run application:

```bash
streamlit run app.py
```

---

## Example Queries

* What are Amazon's AI investments and risks?
* Compare Amazon and Microsoft AI strategy.
* How optimistic is Nvidia about AI growth?

---

## Future Improvements

* Entity-aware reranking for company comparisons
* FinBERT sentiment integration
* Financial trend analysis
* Cloud deployment

---

## Author

Abhijit Saundankar

