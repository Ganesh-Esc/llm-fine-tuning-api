from src.data_ingestion import load_and_split_dataset

train_ds, test_ds = load_and_split_dataset(
    "HuggingFaceH4/CodeAlpaca_20K"
)

print(train_ds)
print(test_ds)