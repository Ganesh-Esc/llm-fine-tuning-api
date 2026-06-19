from transformers import AutoTokenizer

MODEL_NAME = "facebook/opt-125m"

def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer