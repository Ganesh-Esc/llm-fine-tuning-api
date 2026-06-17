#data_ingestion.py
from datasets import load_dataset

def load_and_split_dataset(
        dataset_name:str,
        test_size:float=0.2,
        seed:int=42
):
    dataset=load_dataset(
        dataset_name,
        split="train"
    )
    dataset = dataset.shuffle(seed=seed)
    dataset_split=dataset.train_test_split(
        test_size=test_size,
        seed=seed
    )

    return(
        dataset_split["train"],
        dataset_split["test"]
    )
