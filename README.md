# SessionSense
### Intelligent Next-Item Recommendation Engine

SessionSense is a session-based recommendation system that predicts a user's next likely item from their recent interaction history.

It explores traditional collaborative filtering and neural sequential recommendation, combining **Item-KNN and GRU4Rec using Reciprocal Rank Fusion (RRF)**.

## Key Results

Evaluated on 48,621 eligible test examples from the RetailRocket dataset.

| Model | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|
| Popularity | 0.0101 | — | — |
| Item-KNN | 0.2670 | 0.0989 | 0.1363 |
| GRU4Rec | 0.1754 | 0.0771 | 0.0992 |
| **Hybrid (KNN + GRU4Rec)** | **0.2935** | **0.1172** | **0.1567** |

The hybrid model improves Recall@20 by approximately **9.95%** over Item-KNN.

## Dataset

**RetailRocket recommender system dataset**

- 2.75 million interaction events
- 1.4 million unique visitors
- 235,061 unique items
- 1.76 million constructed sessions
- 30-minute inactivity threshold for session construction

The data was split chronologically into training, validation and test sets. The item vocabulary was constructed using training data only.

## Models

- **Popularity:** Frequency-based recommendation baseline.
- **Item-KNN:** Item co-occurrence and similarity-based collaborative filtering.
- **GRU4Rec:** Sequential recommendation using a Gated Recurrent Unit network.
- **SASRec:** Self-attention-based sequential recommendation experiment.
- **Hybrid:** Combines Item-KNN and GRU4Rec rankings using Reciprocal Rank Fusion.

### Hybrid Configuration

| Parameter | Value |
|---|---:|
| Candidate depth | 100 |
| Item-KNN weight | 1.0 |
| GRU4Rec weight | 0.75 |
| RRF constant | 60 |
| Final recommendations | 20 |

## System Architecture

```text
User Interaction History
          |
          v
   History Processing
          |
     +----+----+
     |         |
     v         v
  Item-KNN   GRU4Rec
     |         |
     v         v
  Candidates Candidates
     |         |
     +----+----+
          |
          v
 Reciprocal Rank Fusion
          |
          v
 Top-20 Recommendations
          |
          v
       FastAPI
```

## API

The project exposes recommendation functionality through FastAPI.

Start the API:

```bash
python -m uvicorn src.api.main:app --reload
```

Open Swagger documentation:

http://127.0.0.1:8000/docs

### Endpoints

- `GET /health` — checks API and model status.
- `POST /recommend` — generates next-item recommendations.

Example request:

```json
{
  "item_history": [6, 15, 16, 17, 19],
  "top_k": 20
}
```

## Technology Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Recommendation:** Item-KNN, GRU4Rec, SASRec, RRF
- **API:** FastAPI, Uvicorn
- **Data Processing:** Pandas, NumPy
- **Model Persistence:** PyTorch checkpoints, Joblib

## Project Structure

```text
SessionSense/
|
+-- data/                 # Dataset and processed data (not tracked)
+-- models/               # Trained model artifacts (not tracked)
+-- notebooks/            # Exploratory analysis
+-- reports/              # Evaluation and project reports
+-- src/
|   +-- api/
|   +-- data/
|   +-- evaluation/
|   +-- inference/
|   +-- models/
|
+-- requirements.txt
+-- requirements-dev.txt
+-- README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/GSSanjaykumar/SessionSense.git
cd SessionSense
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

For the core project:

```bash
python -m pip install -r requirements.txt
```

For notebooks and development tools:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. PyTorch and CUDA

The requirements file specifies the PyTorch version, but the appropriate installation depends on your operating system and hardware.

For GPU acceleration, install a PyTorch build compatible with your CUDA environment. Refer to the official installation selector:

https://pytorch.org/get-started/locally/

Verify GPU availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 5. Dataset and Model Artifacts

The original dataset, processed data and trained model artifacts are excluded from this Git repository to keep it lightweight.

Before running inference or the API, you must:

- Obtain the RetailRocket dataset.
- Prepare the processed data and vocabulary files expected by the project.
- Train or obtain the required Item-KNN and GRU4Rec model artifacts.
- Place the files in the expected `data/` and `models/` locations.

These artifacts are not automatically downloaded by the setup commands.

## Project Notes

- Evaluation uses a held-out chronological test set.
- Hybrid configuration was selected using validation data.
- Test results were evaluated without tuning on the test set.
- SASRec was included as an experimental comparison model.

---

**SessionSense** — Exploring collaborative filtering, sequential learning and hybrid recommendation systems.
