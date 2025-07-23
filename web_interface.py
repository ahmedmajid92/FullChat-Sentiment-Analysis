import gradio as gr
import sys
import os
import json
from typing import List, Dict, Any

# Add the src directory to the path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

# Import your sentiment analysis system
from core.sentiment_analyzer import SentimentAnalyzer
from core.language_detector import LanguageDetector

class ChatSentimentAnalyzer:
    def __init__(self):
        self.sentiment_analyzer = SentimentAnalyzer()
        self.language_detector = LanguageDetector()
    
    def analyze_conversation(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Analyze the sentiment of an entire conversation
        """
        if not messages:
            return {"error": "No messages provided"}
        
        # Analyze each message
        message_results = []
        overall_sentiment_scores = {"positive": 0, "negative": 0, "neutral": 0}
        problem_indicators = []
        
        for msg in messages:
            if "content" not in msg:
                continue
                
            content = msg["content"]
            role = msg.get("role", "unknown")
            
            # Skip assistant messages for sentiment analysis
            if role == "assistant":
                continue
            
            # Analyze sentiment
            sentiment_result = self.sentiment_analyzer.analyze(content)
            language = self.language_detector.detect_language(content)
            
            message_results.append({
                "role": role,
                "content": content,
                "language": language,
                "sentiment": sentiment_result
            })
            
            # Accumulate overall sentiment
            label = sentiment_result["polarity"]["label"].lower()
            score = sentiment_result["polarity"]["score"]
            
            if label in overall_sentiment_scores:
                overall_sentiment_scores[label] += score
            
            # Check for problem indicators
            problem_keywords = [
                # English
                "problem", "issue", "bug", "error", "broken", "not working", "failed", "frustrated",
                "disappointed", "angry", "help", "support", "complaint", "fix",
                # Arabic
                "مشكلة", "خطأ", "مشكلة تقنية", "لا يعمل", "محبط", "غاضب", "مساعدة", "دعم", "شكوى",
                # Iraqi
                "ماكو", "مشكلة", "مزعج", "ما يشتغل", "خرب", "تعبان"
            ]
            
            if any(keyword in content.lower() for keyword in problem_keywords):
                problem_indicators.append({
                    "message": content,
                    "sentiment": sentiment_result["polarity"]["label"]
                })
        
        # Determine overall sentiment
        total_scores = sum(overall_sentiment_scores.values())
        if total_scores == 0:
            overall_label = "Neutral"
            overall_score = 0.5
        else:
            # Find dominant sentiment
            max_sentiment = max(overall_sentiment_scores.items(), key=lambda x: x[1])
            overall_label = max_sentiment[0].capitalize()
            overall_score = max_sentiment[1] / len([m for m in messages if m.get("role") != "assistant"])
        
        # Determine if there's a problem
        has_problem = len(problem_indicators) > 0
        problem_resolved = False
        
        if has_problem:
            # Check if problem seems resolved (positive sentiment in later messages)
            last_user_messages = [m for m in message_results[-2:] if m["role"] == "user"]
            if last_user_messages:
                last_sentiment = last_user_messages[-1]["sentiment"]["polarity"]["label"]
                problem_resolved = last_sentiment == "Positive"
        
        # Generate problem description
        problem_description = "No issues detected"
        if has_problem:
            if any("notification" in p["message"].lower() or "اشعار" in p["message"] for p in problem_indicators):
                problem_description = "Notifications issue requiring attention"
            elif any("support" in p["message"].lower() or "دعم" in p["message"] for p in problem_indicators):
                problem_description = "Unresolved support issue requiring attention"
            else:
                problem_description = "Technical or service issue detected"
        
        return {
            "polarity": {
                "label": overall_label,
                "score": min(overall_score, 1.0)
            },
            "problem": {
                "exists": has_problem,
                "description": problem_description,
                "resolved": problem_resolved
            },
            "detailed_analysis": message_results,
            "conversation_stats": {
                "total_messages": len(messages),
                "user_messages": len([m for m in messages if m.get("role") == "user"]),
                "assistant_messages": len([m for m in messages if m.get("role") == "assistant"]),
                "sentiment_breakdown": overall_sentiment_scores
            }
        }

# Initialize the analyzer
chat_analyzer = ChatSentimentAnalyzer()

def analyze_chat_input(chat_json: str) -> str:
    """
    Process the chat input and return analysis results
    """
    try:
        # Parse the JSON input
        messages = json.loads(chat_json)
        
        # Validate input
        if not isinstance(messages, list):
            return json.dumps({"error": "Input must be a list of messages"}, indent=2)
        
        # Analyze the conversation
        result = chat_analyzer.analyze_conversation(messages)
        
        # Return formatted JSON
        return json.dumps(result, indent=2, ensure_ascii=False)
        
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON format: {str(e)}"}, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Analysis failed: {str(e)}"}, indent=2)

def create_sample_chat():
    """Create sample chat data for testing"""
    sample_chats = {
        "Iraqi Negative Support Issue": [
            {"role": "user", "content": "الاشعارات ما توصلني ابد وضاع علي عرض مهم"},
            {"role": "assistant", "content": "اسف على هذا! هل تأكدت من اعدادات الاشعارات بحسابك؟"},
            {"role": "user", "content": "صدك؟ عدلتها مرتين وكلمت الدعم مرات عديدة بدون فايدة"},
            {"role": "assistant", "content": "افهم احباطك. خلي اعطيك خطوات بديلة لتفعيل الإشعارات"},
            {"role": "user", "content": "كافي شرح! جربت كل شي وعيني صارت حمرة من كثر ما اقرأ تعليمات"},
            {"role": "assistant", "content": "اعتذر بشدة، راح احول طلبك للقسم التقني للمراجعة الفورية"}
        ],
        "English Positive Experience": [
            {"role": "user", "content": "Hi! I just wanted to say thank you for the amazing service"},
            {"role": "assistant", "content": "Thank you so much! We're delighted to hear that."},
            {"role": "user", "content": "The product works perfectly and the support team was fantastic!"},
            {"role": "assistant", "content": "That's wonderful feedback! Is there anything else we can help you with?"},
            {"role": "user", "content": "No, everything is perfect. Keep up the great work!"}
        ],
        "Mixed English Support": [
            {"role": "user", "content": "I'm having trouble with my order. It hasn't arrived yet."},
            {"role": "assistant", "content": "I'm sorry to hear that. Let me check your order status."},
            {"role": "user", "content": "Thanks for checking. I really need it by tomorrow."},
            {"role": "assistant", "content": "I've expedited your order and you should receive it by tomorrow morning."},
            {"role": "user", "content": "That's great! Thank you so much for your help."}
        ]
    }
    return sample_chats

# Create the Gradio interface
def create_interface():
    sample_chats = create_sample_chat()
    
    with gr.Blocks(title="Chat Sentiment Analysis System", theme=gr.themes.Soft()) as interface:
        gr.Markdown("""
        # 🎭 Chat Sentiment Analysis System
        
        Analyze the sentiment of chat conversations in **English**, **Arabic**, and **Iraqi dialect**.
        
        ## How to use:
        1. Paste your chat data as JSON in the input box below
        2. Click "Analyze Chat" to get comprehensive sentiment analysis
        3. Use sample chats to test the system
        
        ### Expected JSON format:
        ```json
        [
            {"role": "user", "content": "Your message here"},
            {"role": "assistant", "content": "Assistant response"},
            {"role": "user", "content": "Another user message"}
        ]
        ```
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📝 Sample Chats")
                sample_dropdown = gr.Dropdown(
                    choices=list(sample_chats.keys()),
                    label="Select a sample chat",
                    value=list(sample_chats.keys())[0]
                )
                load_sample_btn = gr.Button("Load Sample", variant="secondary")
                
            with gr.Column(scale=2):
                chat_input = gr.Textbox(
                    label="Chat Messages (JSON format)",
                    placeholder="Paste your chat JSON here...",
                    lines=10,
                    value=json.dumps(sample_chats[list(sample_chats.keys())[0]], indent=2, ensure_ascii=False)
                )
        
        analyze_btn = gr.Button("🔍 Analyze Chat", variant="primary", size="lg")
        
        with gr.Row():
            result_output = gr.Textbox(
                label="Analysis Results",
                lines=20,
                placeholder="Analysis results will appear here...",
                interactive=False
            )
        
        gr.Markdown("""
        ### 📊 Analysis Output Explanation:
        - **polarity**: Overall sentiment (Positive/Negative/Neutral) with confidence score
        - **problem**: Detection of issues, problems, or support requests
        - **detailed_analysis**: Per-message breakdown with language detection
        - **conversation_stats**: Summary statistics of the conversation
        """)
        
        # Event handlers
        def load_sample_chat(selected_sample):
            return json.dumps(sample_chats[selected_sample], indent=2, ensure_ascii=False)
        
        load_sample_btn.click(
            load_sample_chat,
            inputs=[sample_dropdown],
            outputs=[chat_input]
        )
        
        analyze_btn.click(
            analyze_chat_input,
            inputs=[chat_input],
            outputs=[result_output]
        )
        
        # Auto-analyze when a sample is loaded
        sample_dropdown.change(
            lambda x: (json.dumps(sample_chats[x], indent=2, ensure_ascii=False), 
                      analyze_chat_input(json.dumps(sample_chats[x]))),
            inputs=[sample_dropdown],
            outputs=[chat_input, result_output]
        )
    
    return interface

if __name__ == "__main__":
    # Create and launch the interface
    interface = create_interface()
    
    print("🚀 Launching Chat Sentiment Analysis Web Interface...")
    print("📱 The interface will open in your default web browser")
    print("🔗 You can also access it at: http://localhost:7860")
    
    interface.launch(
        server_name="localhost",
        server_port=7860,
        share=False,  # Set to True if you want a public link
        debug=False
    )