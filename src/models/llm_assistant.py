from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, StoppingCriteria, StoppingCriteriaList
import torch

# Cache for models and tokenizers to avoid reloading
llm_cache = {}

def get_llm_pipeline(model_name):
    """
    Loads a text-generation pipeline from cache or from Hugging Face.
    Uses device_map="auto" and 8-bit quantization for efficiency.
    """
    if model_name in llm_cache:
        return llm_cache[model_name]

    print(f"Loading LLM assistant: {model_name}...")
    # Add trust_remote_code=True for models with custom code
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # For aragpt2, add a padding token if it doesn't exist
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Load model with optimizations and the required trust_remote_code flag
    lm = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        load_in_8bit=True, # Use 8-bit quantization to save memory
        trust_remote_code=True # Allow custom code for models like aragpt2
    )

    pipe = pipeline(
        "text-generation",
        model=lm,
        tokenizer=tok,
        max_new_tokens=40,
        temperature=0.1, # Slightly more creative than 0.0
    )
    
    llm_cache[model_name] = pipe
    print(f"LLM assistant {model_name} loaded successfully.")
    return pipe

# Define a custom stopping criteria class
class StopOnSequences(StoppingCriteria):
    def __init__(self, stop_sequences, tokenizer):
        self.stop_sequences = stop_sequences
        self.tokenizer = tokenizer

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Get the generated text as a string
        generated_text = self.tokenizer.decode(input_ids[0])
        
        # Check if any of the stop sequences are in the generated text
        for seq in self.stop_sequences:
            if seq in generated_text:
                return True
        return False

def llm_verdict(model_name, chat_text, language="en"):
    """
    Gets a verdict from an LLM on whether a customer's problem was resolved.
    """
    try:
        pipe = get_llm_pipeline(model_name)
        
        prompt_templates = {
            "en": (
              "You are a support-quality auditor.\n"
              "Conversation:\n"
              f"{chat_text}\n\n"
              "Was the customer's problem resolved? Answer RESOLVED or UNRESOLVED, "
              "then give a short reason:\n"),
            "ar": (
              "أنت مدقق جودة خدمة العملاء.\n"
              "المحادثة:\n"
              f"{chat_text}\n\n"
              "هل تم حل مشكلة العميل؟ أجب بكلمة: حُلّت أو لم تُحلّ ثم اذكر سبباً وجيزاً:\n")
        }
        
        prompt = prompt_templates.get(language, prompt_templates["en"])
        
        # Define stop sequences to prevent the model from rambling
        stop_sequences = ["\n\n", "User:", "Assistant:", "Customer:"]
        
        # Create an instance of our custom stopping criteria
        stopping_criteria = StoppingCriteriaList([StopOnSequences(stop_sequences, pipe.tokenizer)])
        
        # Generate text using the robust stopping criteria
        reply = pipe(
            prompt, 
            do_sample=True, 
            pad_token_id=pipe.tokenizer.eos_token_id,
            stopping_criteria=stopping_criteria
        )[0]["generated_text"]
        
        # Extract only the generated part
        verdict = reply.replace(prompt, "").strip()

        # Clean up the verdict by taking only the first meaningful line
        first_line = verdict.split('\n')[0].strip()
        
        return first_line

    except Exception as e:
        print(f"Error during LLM verdict for model {model_name}: {e}")
        return f"LLM_ERROR: {e}"