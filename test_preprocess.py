from src.data_ingestion import load_and_split_dataset
from src.preprocess import format_prompt

train_ds, test_ds = load_and_split_dataset(
    "HuggingFaceH4/CodeAlpaca_20K"
)

formatted_ds = train_ds.map(format_prompt)

print(formatted_ds[0])