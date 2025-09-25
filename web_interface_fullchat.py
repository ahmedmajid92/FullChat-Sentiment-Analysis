import gradio as gr
import sys
import os
import json
from typing import List, Dict, Any

# Add the src directory to the path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

# Import your full-chat analyzer
from core.conversation_analyzer_fullchat import ChatSentimentAnalyzerFullChat

# Initialize the analyzer (loads models/fullchat-multilingual-v1 by default)
chat_analyzer = ChatSentimentAnalyzerFullChat()


def _concat(messages: List[Dict[str, str]]) -> str:
    """Helper: join messages like the model sees them."""
    return "  ".join(f"[{m['role'].upper()}] {m['content']}" for m in messages)


def analyze_chat_input(chat_json: str, show_debug: bool = False) -> str:
    """
    Process the chat input and return analysis results.
    If show_debug=True, include raw head probabilities from the model.
    """
    try:
        messages = json.loads(chat_json)
        if not isinstance(messages, list):
            return json.dumps({"error": "Input must be a list of messages"}, indent=2, ensure_ascii=False)

        result = chat_analyzer.analyze_conversation(messages)

        if show_debug:
            # Pull raw head probabilities (polarity, problem, resolved)
            try:
                text = _concat(messages)
                ps, pp, pr = chat_analyzer.model._forward_text(text)  # private but useful for debugging
                result["debug_heads"] = {
                    "polarity_probs": {"negative": round(ps[0],4), "neutral": round(ps[1],4), "positive": round(ps[2],4)},
                    "problem_probs":  {"no_problem": round(pp[0],4), "problem": round(pp[1],4)},
                    "resolved_probs": {"unresolved": round(pr[0],4), "resolved": round(pr[1],4)}
                }
            except Exception as e:
                result["debug_heads_error"] = f"Could not fetch raw head probs: {e}"

        return json.dumps(result, indent=2, ensure_ascii=False)

    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON: {str(e)}"}, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"Analysis failed: {str(e)}"}, indent=2, ensure_ascii=False)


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
        "English Positive (Resolved)": [
            {"role": "user", "content": "Payment failed twice today."},
            {"role": "assistant", "content": "Sorry about that—let me check."},
            {"role": "assistant", "content": "I’ve restored the payment; please try again now."},
            {"role": "user", "content": "Tried again and it works!"},
            {"role": "assistant", "content": "Great—glad it’s resolved. Anything else I can help with?"}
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


def create_interface():
    sample_chats = create_sample_chat()

    with gr.Blocks(title="Chat Sentiment Analysis (Full-Chat Model)", theme=gr.themes.Soft()) as interface:
        gr.Markdown("""
        # 🎭 Chat Sentiment Analysis — Full-Chat Model
        
        Analyze the sentiment and resolution status of chat conversations in **English**, **Arabic**, and **Iraqi dialect**.
        
        **How to use**
        1. Paste your chat data as JSON (list of `{role, content}` objects)
        2. Click **Analyze Chat**
        3. Optionally toggle **Show debug head scores** to inspect raw model probabilities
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
                show_debug = gr.Checkbox(label="Show debug head scores", value=False)

            with gr.Column(scale=2):
                chat_input = gr.Textbox(
                    label="Chat Messages (JSON format)",
                    placeholder='[\n  {"role":"user","content":"..."}\n]',
                    lines=12,
                    value=json.dumps(sample_chats[list(sample_chats.keys())[0]], indent=2, ensure_ascii=False)
                )

        analyze_btn = gr.Button("🔍 Analyze Chat", variant="primary")

        result_output = gr.Textbox(
            label="Analysis Results",
            lines=24,
            placeholder="Analysis results will appear here...",
            interactive=False
        )

        gr.Markdown("""
        **Output fields**
        - `polarity`: Overall sentiment (Negative/Neutral/Positive) with confidence
        - `problem`: `exists` + `resolved` flags
        - `final`: Single label used by downstream systems
        - `detailed_analysis`: Per-message sentiment (for UI)
        - *(If enabled)* `debug_heads`: raw head probabilities
        """)

        # Handlers
        def load_sample_chat(selected_sample):
            return json.dumps(sample_chats[selected_sample], indent=2, ensure_ascii=False)

        load_sample_btn.click(load_sample_chat, inputs=[sample_dropdown], outputs=[chat_input])
        analyze_btn.click(analyze_chat_input, inputs=[chat_input, show_debug], outputs=[result_output])

        # Auto-analyze when a sample is selected
        def auto_analyze(selected_sample, dbg):
            data = json.dumps(sample_chats[selected_sample], indent=2, ensure_ascii=False)
            return data, analyze_chat_input(data, dbg)

        sample_dropdown.change(auto_analyze, inputs=[sample_dropdown, show_debug], outputs=[chat_input, result_output])

    return interface


if __name__ == "__main__":
    app = create_interface()
    print("🚀 Launching Full-Chat Sentiment Web UI on http://localhost:7861")
    app.launch(server_name="localhost", server_port=7861, share=False, debug=False)
