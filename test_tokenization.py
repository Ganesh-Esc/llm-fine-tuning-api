from src.data_ingestion import load_and_split_dataset
from src.preprocess import format_prompt, tokenize_function
from src.tokenizer_utils import get_tokenizer

train_ds, _ = load_and_split_dataset(
    "HuggingFaceH4/CodeAlpaca_20K"
)

train_ds = train_ds.map(format_prompt)

tokenizer = get_tokenizer()

tokenized_ds = train_ds.map(
    lambda x: tokenize_function(x, tokenizer)
)

print(tokenized_ds[0].keys())

print("\nInput ID Length:")
print(len(tokenized_ds[0]["input_ids"]))

print("\nAttention Mask Length:")
print(len(tokenized_ds[0]["attention_mask"]))