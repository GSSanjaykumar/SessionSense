
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StrictInt, StrictStr

from src.inference.hybrid_recommender import HybridRecommender


# --------------------------------------------------
# 1. REQUEST SCHEMA
# --------------------------------------------------

class RecommendationRequest(BaseModel):

    item_history: list[StrictInt] = Field(
    min_length=1,
    description="Previously interacted integer item IDs"
)
    top_k: StrictInt = Field(
        default=20,
        ge=1,
        le=20,
        description="Number of recommendations (1 to 20)"
    )


# --------------------------------------------------
# 2. RESPONSE SCHEMAS
# --------------------------------------------------

class RecommendationItem(BaseModel):

    item_id: int
    score: float
    knn_rank: int | None
    gru_rank: int | None


class RecommendationResponse(BaseModel):

    history_length: int
    recommendation_count: int
    recommendations: list[RecommendationItem]


# --------------------------------------------------
# 3. MODEL INITIALIZATION
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting SessionSense API...")
    print("Loading recommendation models...")

    recommender = HybridRecommender()

    app.state.recommender = recommender

    print("SessionSense API is ready!")

    yield

    print("Shutting down SessionSense API...")


# --------------------------------------------------
# 4. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="SessionSense API",
    description=(
        "Hybrid next-item recommendation engine "
        "using Item-KNN and GRU4Rec."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 5. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "project": "SessionSense",
        "message": "Intelligent Next-Item Recommendation Engine",
        "status": "running",
        "docs": "/docs"
    }


# --------------------------------------------------
# 6. HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health(request: Request):

    recommender = getattr(
        request.app.state,
        "recommender",
        None
    )

    if recommender is None:

        return {
            "status": "not_ready",
            "model_loaded": False
        }

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(recommender.device)
    }


# --------------------------------------------------
# 7. RECOMMENDATION ENDPOINT
# --------------------------------------------------

@app.post(
    "/recommend",
    response_model=RecommendationResponse
)
def recommend_items(
    payload: RecommendationRequest,
    request: Request
):

    recommender = request.app.state.recommender

    try:

        recommendations = recommender.recommend(
            item_history=payload.item_history,
            top_k=payload.top_k
        )

        return {
            "history_length": len(payload.item_history),
            "recommendation_count": len(recommendations),
            "recommendations": recommendations
        }

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )
