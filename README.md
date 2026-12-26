\# SessionSense

\### Intelligent Next-Item Recommendation Engine



SessionSense is a session-based recommendation system that predicts a user's next likely item from their recent interaction history.



It explores traditional collaborative filtering and neural sequential recommendation, combining \*\*Item-KNN and GRU4Rec using Reciprocal Rank Fusion (RRF)\*\*.



\## Key Results



Evaluated on 48,621 eligible test examples from the RetailRocket dataset.



| Model | Recall@20 | MRR@20 | NDCG@20 |

|---|---:|---:|---:|

| Popularity | 0.0101 | — | — |

| Item-KNN | 0.2670 | 0.0989 | 0.1363 |

| GRU4Rec | 0.1754 | 0.0771 | 0.0992 |

| \*\*Hybrid (KNN + GRU4Rec)\*\* | \*\*0.2935\*\* | \*\*0.1172\*\* | \*\*0.1567\*\* |



The hybrid model improves Recall@20 by approximately \*\*9.95%\*\* over Item-KNN.



\## Dataset



\*\*RetailRocket recommender system dataset\*\*



\- 2.75 million interaction events

\- 1.4 million unique visitors

\- 235,061 unique items

\- 1.76 million constructed sessions

\- 30-minute inactivity threshold for session construction



The data was split chronologically into training, validation and test sets. The item vocabulary was constructed using training data only.



\## Models



\- \*\*Popularity:\*\* Frequency-based recommendation baseline.

\- \*\*Item-KNN:\*\* Item co-occurrence and similarity-based collaborative filtering.

\- \*\*GRU4Rec:\*\* Sequential recommendation using a Gated Recurrent Unit network.

\- \*\*SASRec:\*\* Self-attention-based sequential recommendation experiment.

\- \*\*Hybrid:\*\* Combines Item-KNN and GRU4Rec rankings using Reciprocal Rank Fusion.



\### Hybrid Configuration



| Parameter | Value |

|---|---:|

| Candidate depth | 100 |

| Item-KNN weight | 1.0 |

| GRU4Rec weight | 0.75 |

| RRF constant | 60 |

| Final recommendations | 20 |



\## System Architecture



```text

User Interaction History

&#x20;         |

&#x20;         v

&#x20;  History Processing

&#x20;         |

&#x20;    +----+----+

&#x20;    |         |

&#x20;    v         v

&#x20; Item-KNN   GRU4Rec

&#x20;    |         |

&#x20;    v         v

&#x20; Candidates Candidates

&#x20;    |         |

&#x20;    +----+----+

&#x20;         |

&#x20;         v

&#x20; Reciprocal Rank Fusion

&#x20;         |

&#x20;         v

&#x20; Top-N Recommendations

&#x20;         |

&#x20;         v

&#x20;      FastAPI

```



\## API



The project exposes recommendation functionality through FastAPI.



Start the API:



```bash

python -m uvicorn src.api.main:app --reload

```



Open Swagger documentation:



`http://127.0.0.1:8000/docs`



\### Endpoints



\- `GET /health` — checks API and model status.

\- `POST /recommend` — generates next-item recommendations.



Example request:



```json

{

&#x20; "item\_history": \[6, 15, 16, 17, 19],

&#x20; "top\_k": 20

}

```



\## Technology Stack



\- \*\*Language:\*\* Python

\- \*\*Deep Learning:\*\* PyTorch

\- \*\*Recommendation:\*\* Item-KNN, GRU4Rec, SASRec, RRF

\- \*\*API:\*\* FastAPI, Uvicorn

\- \*\*Data Processing:\*\* Pandas, NumPy

\- \*\*Model Persistence:\*\* PyTorch checkpoints, Joblib



\## Project Structure



```text

SessionSense/

├── data/

├── models/

├── notebooks/

├── reports/

├── src/

├── requirements.txt

└── README.md

```



\## Running Locally



Clone the repository and install dependencies:



```bash

git clone <your-repository-url>

cd SessionSense

python -m venv .venv

```



Activate the environment on Windows:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Ensure the processed data and trained model files are available before running inference or the API.



\---



\*\*SessionSense\*\* — Exploring collaborative filtering, sequential learning and hybrid recommendation systems.

