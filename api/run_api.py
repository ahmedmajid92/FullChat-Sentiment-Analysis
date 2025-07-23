"""
Startup script for the Chat Sentiment Analysis API
"""
import uvicorn
import sys
import os

# Add the current directory to path
sys.path.insert(0, os.path.dirname(__file__))

if __name__ == "__main__":
    print("🚀 Starting Chat Sentiment Analysis API...")
    print("📝 API Documentation will be available at: http://localhost:8000/docs")
    print("🔍 Health check available at: http://localhost:8000/api/health")
    print("📊 Analysis endpoint: http://localhost:8000/api/check")
    print("⏹️  Press Ctrl+C to stop the server")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )