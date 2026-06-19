#train.py
from transformers import Trainer

def build_trainer(
        model,
        args,
        train_datasets,
        tokenizer
):
    trainer= Trainer (
        model=model,
        args=args,
        train_dataset=train_datasets,
        processing_class=tokenizer  
    )
    return trainer