import sys
import os
from typing import List, Dict, Any

# Add the src directory to the path
src_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, src_path)

from core.sentiment_analyzer import SentimentAnalyzer
from core.language_detector import LanguageDetector
from data.word_lists import problem_keywords
from models.llm_assistant import llm_verdict

class ChatSentimentAnalyzer:
    def __init__(self):
        self.sentiment_analyzer = SentimentAnalyzer()
        self.language_detector = LanguageDetector()
        self.llm_models = {
            "english": "facebook/opt-1.3b",
            "arabic": "aubmindlab/aragpt2-large",
            "iraqi": "aubmindlab/aragpt2-large" # Use Arabic model for Iraqi dialect
        }

    def analyze_conversation(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        if not messages:
            return {"error": "No messages provided"}

        message_results = []
        overall_sentiment_scores = {"positive": 0, "negative": 0, "neutral": 0}
        problem_indicators = []
        conversation_languages = []

        user_messages_content = [msg["content"] for msg in messages if msg.get("role") == "user"]
        if not user_messages_content:
            return {
                "polarity": {"label": "Neutral", "score": 0.5},
                "problem": {"exists": False, "description": "No user messages to analyze.", "resolved": True},
                "detailed_analysis": [],
                "conversation_stats": {}
            }

        for msg in messages:
            content = msg.get("content", "")
            role = msg.get("role", "unknown")

            if role == "assistant":
                continue

            sentiment_result = self.sentiment_analyzer.analyze(content)
            language = self.language_detector.detect_language(content)
            conversation_languages.append(language)

            message_results.append({
                "role": role, "content": content, "language": language, "sentiment": sentiment_result
            })

            label = sentiment_result["polarity"]["label"].lower()
            score = sentiment_result["polarity"]["score"]
            if label in overall_sentiment_scores:
                overall_sentiment_scores[label] += score

            if any(keyword in content.lower() for keyword in problem_keywords):
                problem_indicators.append({"message": content, "sentiment": sentiment_result["polarity"]["label"]})

        total_scores = sum(overall_sentiment_scores.values())
        if total_scores == 0:
            overall_label, overall_score = "Neutral", 0.5
        else:
            max_sentiment = max(overall_sentiment_scores.items(), key=lambda x: x[1])
            overall_label = max_sentiment[0].capitalize()
            overall_score = max_sentiment[1] / len(user_messages_content)

        has_problem = len(problem_indicators) > 0
        problem_description = "No issues detected"
        problem_resolved = False # Default to False if a problem exists
        llm_reason = None

        if has_problem:
            # **FIX:** The description is now the first message that indicated a problem.
            problem_description = problem_indicators[0]['message']

            last_user_message = message_results[-1] if message_results else None
            # Check for simple resolution (e.g., user says "thanks!")
            if last_user_message and last_user_message["sentiment"]["polarity"]["label"] == "Positive":
                problem_resolved = True
                llm_reason = "Problem appears resolved based on final positive sentiment."
            else:
                # Fallback to LLM assistant for a more nuanced verdict
                dominant_lang = max(set(conversation_languages), key=conversation_languages.count)
                llm_model_name = self.llm_models.get(dominant_lang)
                
                if llm_model_name:
                    chat_text = "\n".join([f'{m["role"]}: {m["content"]}' for m in messages])
                    verdict = llm_verdict(llm_model_name, chat_text, language=dominant_lang if dominant_lang != 'iraqi' else 'ar')
                    
                    # **FIX:** Handle LLM errors gracefully without overwriting the description
                    if "LLM_ERROR" in verdict:
                        problem_resolved = False # Cannot determine resolution
                        llm_reason = f"LLM Assistant failed to provide a verdict. Error: {verdict}"
                    else:
                        # LLM succeeded, use its verdict for resolution status and reason
                        if "RESOLVED" in verdict.upper() or "حُلَّت" in verdict:
                            problem_resolved = True
                        
                        # The cleaned verdict from the LLM is the reason for the resolution status
                        llm_reason = verdict.replace("RESOLVED:", "").replace("UNRESOLVED:", "").replace("حُلَّت", "").replace("لم تُحلّ", "").strip()

        return {
            "polarity": {"label": overall_label, "score": min(overall_score, 1.0)},
            "problem": {
                "exists": has_problem,
                "description": problem_description, # Now correctly sourced from the chat
                "resolved": problem_resolved,
                "llm_reason": llm_reason # This field now holds the LLM's verdict or error
            },
            "detailed_analysis": message_results,
            "conversation_stats": {
                "total_messages": len(messages),
                "user_messages": len(user_messages_content),
                "assistant_messages": len(messages) - len(user_messages_content),
                "sentiment_breakdown": overall_sentiment_scores
            }
        }