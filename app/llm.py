import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

TOK = AutoTokenizer.from_pretrained("distilgpt2")
MODEL = AutoModelForCausalLM.from_pretrained("distilgpt2")

def generate(prompt: str, max_new_tokens=120, temperature=0.7):
    inputs = TOK(prompt, return_tensors="pt")
    with torch.no_grad():
        out = MODEL.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, pad_token_id=TOK.eos_token_id)
    return TOK.decode(out[0], skip_special_tokens=True)
