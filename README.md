# 🚀 Intelligent Customer Support Ticket Routing System (NLP + MLOps)

## 📌 Overview

An AI-powered system that automates customer support by classifying
tickets, prioritizing them using sentiment analysis, routing to the
correct department, and generating empathetic responses using LLMs.

------------------------------------------------------------------------

## 🎯 Problem Statement

Manual ticket handling leads to: - ⏳ Delays in response - ❌ Incorrect
routing - 😐 Lack of empathy in replies

------------------------------------------------------------------------


https://github.com/user-attachments/assets/f390307b-afc5-481d-9ad3-eed18ff48a46


## 💡 Solution

This system: - 🧠 Classifies tickets (DistilBERT) - ⚡ Assigns priority
(Sentiment Analysis) - 🏢 Routes to correct department - 🤖 Generates
empathetic responses (LLM)

------------------------------------------------------------------------

## 🏗️ Architecture

    User → Streamlit UI → FastAPI → NLP Models → Redis → Response

------------------------------------------------------------------------

## 🔄 Pipeline

1.  ✍️ User submits ticket\
2.  🧹 Text preprocessing\
3.  🧠 Intent classification\
4.  😊 Sentiment → Priority\
5.  🏢 Routing\
6.  🤖 LLM response\
7.  ⚡ Cache (Redis)\
8.  📤 Output

------------------------------------------------------------------------

## 🧠 Models Used

-   DistilBERT (Intent)
-   Sentiment Model
-   all-MiniLM-L6-v2 (Embeddings)
-   BERTopic (dev phase)
-   llama-3.1-8b-instant (Groq LLM)

------------------------------------------------------------------------

## 📊 Dataset

-   Twitter Customer Support Dataset (TWCS)
-   Filtered: AmazonHelp + English only

------------------------------------------------------------------------

## ✨ Features

-   🧠 NLP-based classification
-   ⚡ Priority detection
-   🏢 Auto routing
-   🤖 LLM responses
-   ⚡ Redis caching
-   🔄 Async API
-   🐳 Docker support

------------------------------------------------------------------------

## 🗂️ Project Structure
```text
   .
├── app/                         # 🚀 Core backend application
│   ├── api/                    # FastAPI routes (endpoints)
│   │   ├── routes.py
│   │   └── __init__.py
│   │
│   ├── cache/                  # Redis caching layer
│   │   ├── redis_client.py
│   │   └── __init__.py
│   │
│   ├── core/                   # Configurations & logging
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── __init__.py
│   │
│   ├── models/                 # Model loading & inference logic
│   │   ├── loader.py
│   │   ├── predictors.py
│   │   └── __init__.py
│   │
│   ├── preprocessing/          # Text cleaning & preprocessing
│   │   ├── text_processor.py
│   │   └── __init__.py
│   │
│   ├── services/               # Business logic layer
│   │   ├── inference_service.py
│   │   ├── response_generator.py
│   │   ├── routing_services.py
│   │   ├── sentiment_service.py
│   │   └── __init__.py
│   │
│   ├── utils/                  # Helper utilities
│   │   ├── timing.py
│   │   └── __init__.py
│   │
│   └── main.py                 # FastAPI entry point
│
├── configs/                    # ⚙️ Pipeline configuration files
│   └── pipeline.yaml
│
├── scripts/                    # 🧪 Training scripts
│   └── train.py
│
├── experiments/                # 📓 Research & experimentation (notebooks)
│   └── notebooks/
│       ├── bertopic.ipynb
│       ├── data_audit.ipynb
│       └── embeddings.ipynb
│
├── tests/                      # ✅ Unit tests
│   ├── test_inference.py
│   └── __init__.py
│
├── data/                       # 📊 Dataset (gitignored)
├── results/                    # 📈 Model checkpoints & outputs (gitignored)
├── logs/                       # 📝 Runtime logs (gitignored)
├── app/models/artifacts/       # 🤖 Model weights & tokenizer files (gitignored)
│
├── streamlit_app.py            # 🎫 User-facing UI
├── dashboard.py                # 📊 Admin dashboard (filters + analytics)
│
├── Dockerfile                  # 🐳 Container setup
├── docker-compose.yml          # Multi-service orchestration (API + Redis)
├── environment.yml             # Conda environment
│
├── README.md                   # 📘 Project documentation
├── .gitignore                  # 🚫 Ignored files
└── .env.example                # 🔐 Environment variables template
```
------------------------------------------------------------------------

## ▶️ How to Run

### Docker

    docker-compose up --build

### Local

    conda env create -f environment.yml
    conda activate nlp-tis
    uvicorn app.main:app --reload

------------------------------------------------------------------------

## 🔌 API

### POST /predict

Request:

    {
      "text": "My order is delayed"
    }

Response:

    {
      "response": "Your ticket has been transferred to the relevant department. We understand your concern and will assist you shortly."
    }

------------------------------------------------------------------------

## 🖥️ UI

### 🎫 Ticket UI

-   Input ticket
-   Get AI response

### 📊 Admin Dashboard

-   Filter by:
    -   Intent
    -   Priority
    -   Sentiment
-   Uses logs for analytics

------------------------------------------------------------------------

## ⚡ Caching

-   Redis stores repeated queries
-   Faster responses

------------------------------------------------------------------------

## ⚠️ Limitations

-   Limited dataset
-   No full production deployment

------------------------------------------------------------------------

## 🔮 Future Work

-   🌐 Cloud deployment
-   📊 Advanced monitoring
-   🌍 Multi-language support

------------------------------------------------------------------------

## 👨‍💻 Author

Atharva
