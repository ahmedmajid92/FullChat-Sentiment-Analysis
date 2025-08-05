from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import sys
import os
import json
from datetime import datetime

# Add the src directory to the path
src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src')
sys.path.insert(0, src_path)

# Import your sentiment analysis system
from core.conversation_analyzer import ChatSentimentAnalyzer
from data.word_lists import problem_keywords

# Initialize FastAPI app
app = FastAPI(
    title="Chat Sentiment Analysis API",
    description="API for analyzing sentiment in chat conversations with support for English, Arabic, and Iraqi dialect",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response validation
class ChatMessage(BaseModel):
    role: str = Field(..., description="Role of the message sender (user/assistant)")
    content: str = Field(..., description="Content of the message")

class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., description="List of chat messages to analyze")
    
    class Config:
        schema_extra = {
            "example": {
                "messages": [
                    {"role": "user", "content": "I love this product! It's amazing."},
                    {"role": "assistant", "content": "Thank you for your feedback!"},
                    {"role": "user", "content": "The service is excellent and fast."}
                ]
            }
        }

class SentimentResult(BaseModel):
    polarity: Dict[str, Any]
    problem: Dict[str, Any]
    detailed_analysis: List[Dict[str, Any]]
    conversation_stats: Dict[str, Any]
    processing_time: float
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    message: str
    timestamp: str
    version: str

# Initialize chat analyzer
chat_analyzer = ChatSentimentAnalyzer()

# API Endpoints
@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint to verify the API is running and the sentiment analysis system is working
    """
    try:
        # Test the sentiment analyzer with a simple message
        test_message = "This is a test message"
        # Access the underlying analyzer for a simple health check
        test_result = chat_analyzer.sentiment_analyzer.analyze(test_message)
        
        if test_result and "polarity" in test_result:
            status = "healthy"
            message = "Chat Sentiment Analysis API is running correctly"
        else:
            status = "unhealthy"
            message = "Sentiment analysis system not responding correctly"
            
    except Exception as e:
        status = "unhealthy"
        message = f"System error: {str(e)}"
    
    return HealthResponse(
        status=status,
        message=message,
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.post("/api/check", response_model=SentimentResult)
async def analyze_chat(request: ChatRequest):
    """
    Analyze sentiment of a chat conversation
    
    - **messages**: List of chat messages with role and content
    - Returns detailed sentiment analysis including overall sentiment, problem detection, and per-message analysis
    """
    try:
        import time
        start_time = time.time()
        
        # Convert Pydantic models to dict for processing
        messages_dict = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        
        # Validate input
        if not messages_dict:
            raise HTTPException(status_code=400, detail="No messages provided")
        
        # Analyze the conversation
        result = chat_analyzer.analyze_conversation(messages_dict)
        
        # Check for errors in analysis
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Add metadata
        result["processing_time"] = round(processing_time, 4)
        result["timestamp"] = datetime.now().isoformat()
        
        return SentimentResult(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "message": "Chat Sentiment Analysis API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
        "analyze": "/api/check"
    }

# Additional utility endpoints
@app.get("/api/info")
async def api_info():
    """
    Get API information and supported features
    """
    return {
        "api_name": "Chat Sentiment Analysis API",
        "version": "1.0.0",
        "supported_languages": ["English", "Arabic", "Iraqi Dialect"],
        "features": [
            "Sentiment Analysis (Positive/Negative/Neutral)",
            "Language Detection",
            "Problem Detection",
            "Conversation Statistics",
            "Multi-language Support"
        ],
        "endpoints": {
            "health_check": "/api/health",
            "sentiment_analysis": "/api/check",
            "api_documentation": "/docs",
            "api_info": "/api/info"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)