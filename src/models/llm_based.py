import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import json

class LLMAnalyzer:
    def __init__(self):
        self.model_id = "meta-llama/Llama-3.2-3B-Instruct"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Initializing LLM Analyzer on device: {self.device}")

        # For GPU, load with quantization to save memory
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                load_in_4bit=True, # Use 4-bit quantization
                trust_remote_code=True
            )
        else: # For CPU, load without quantization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float32,
                device_map=self.device,
                trust_remote_code=True
            )
            
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]

    def generate_analysis_prompt(self, conversation_text: str) -> str:
        """Creates a detailed, structured prompt for the LLM."""
        
        system_prompt = """
You are an expert multilingual sentiment analysis system. Your task is to analyze a customer support chat conversation.
Analyze the conversation for overall sentiment, identify any specific problems mentioned, and determine if the problem was resolved.
You MUST respond ONLY with a valid JSON object in the following format, with no other text before or after it.

{
  "overall_sentiment": {
    "label": "Positive | Negative | Neutral | Mixed",
    "score": <float between 0.0 and 1.0>,
    "reasoning": "<A brief explanation for the sentiment classification>"
  },
  "problem_detection": {
    "problem_detected": <true | false>,
    "problem_summary": "<A concise summary of the user's problem. If no problem, state 'No problem detected.'>",
    "is_resolved": <true | false | "N/A">
  }
}
"""
        
        user_prompt = f"""
Here is the conversation:
---
{conversation_text}
---
Analyze the conversation and provide the JSON output as instructed.
"""
        return user_prompt

    def analyze(self, conversation_messages: list) -> dict:
        """
        Analyzes a conversation using the LLM and returns a structured dictionary.
        """
        # Format the conversation for the prompt
        conversation_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in conversation_messages])
        
        prompt = self.generate_analysis_prompt(conversation_text)
        
        messages = [
            {"role": "system", "content": "You are an expert multilingual sentiment analysis system. You must follow all instructions precisely."},
            {"role": "user", "content": prompt}
        ]

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model.generate(
            input_ids,
            max_new_tokens=512,
            eos_token_id=self.terminators,
            do_sample=True,
            temperature=0.1, # Low temperature for deterministic JSON output
            top_p=0.9,
        )
        
        response = outputs[0][input_ids.shape[-1]:]
        llm_output_text = self.tokenizer.decode(response, skip_special_tokens=True)

        try:
            # Clean up the output to find the JSON
            json_start = llm_output_text.find('{')
            json_end = llm_output_text.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                clean_json_str = llm_output_text[json_start:json_end]
                return json.loads(clean_json_str)
            else:
                raise ValueError("No JSON object found in LLM output")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error parsing LLM JSON output: {e}")
            print(f"Raw LLM Output: {llm_output_text}")
            return {
                "error": "Failed to parse analysis from LLM.",
                "raw_output": llm_output_text
            }

```

### Step 3: Integrate the LLM into `SentimentAnalyzer`

Now, modify your main analyzer to use this new LLM-based class. This will become the new, more powerful core of your system.

````python
// filepath: c:\Users\Ahmed\Desktop\llm_Chat_Sentiment_analysis\src\core\sentiment_analyzer.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.rule_based import analyze_sentiment as rule_based_analyze
from models.zero_shot import classify_with_zero_shot
from models.llm_based import LLMAnalyzer # <-- IMPORT THE NEW CLASS
from config.settings import SENTIMENT_CONFIG
from core.language_detector import detect_language

class SentimentAnalyzer:
    def __init__(self):
        self.config = SENTIMENT_CONFIG
        # Initialize the new LLM Analyzer. This will take time on first run.
        print("Initializing LLM Analyzer... This may take a few minutes to download the model.")
        self.llm_analyzer = LLMAnalyzer()
        print("LLM Analyzer initialized successfully.")
    
    def analyze(self, text):
        """
        This method is now simplified. The main logic will be in analyze_conversation.
        We keep this for backward compatibility or single-message analysis.
        """
        # For single messages, we can still use the faster zero-shot model.
        return classify_with_zero_shot(text)

    def analyze_conversation_with_llm(self, messages: list) -> dict:
        """
        New primary method to analyze an entire conversation with the LLM
        for deep contextual understanding.
        """
        if not messages:
            return {"error": "No messages provided for conversation analysis."}
            
        # Use the LLM to get a rich analysis
        llm_result = self.llm_analyzer.analyze(messages)

        # Structure the final output to match the API's expectations
        # while incorporating the new, richer data.
        
        # Fallback if LLM fails
        if "error" in llm_result:
            return llm_result

        # Detailed analysis per message (can still use the faster model for this)
        detailed_analysis = []
        for msg in messages:
            if msg.get("role") != "assistant":
                detailed_analysis.append({
                    "role": msg["role"],
                    "content": msg["content"],
                    "language": detect_language(msg["content"]),
                    "sentiment": self.analyze(msg["content"]) # Using faster model for per-message
                })

        final_result = {
            "polarity": llm_result.get("overall_sentiment", {}),
            "problem": llm_result.get("problem_detection", {}),
            "detailed_analysis": detailed_analysis,
            "conversation_stats": {
                "total_messages": len(messages),
                "user_messages": len([m for m in messages if m.get("role") == "user"]),
                "assistant_messages": len([m for m in messages if m.get("role") == "assistant"]),
            }
        }
        return final_result

# ... (keep the rest of the file if needed, but the core logic is now in the class)