#preprocess.py
def format_prompt(example):
    return {
        "text":(
            f"### Instruction:\n"
            f"{example['prompt']}\n\n"
            f"### Response:\n"
            f"{example['completion']}"
        )
    }

def tokenize_function(example,tokenizer):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )