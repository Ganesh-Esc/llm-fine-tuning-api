from src.data_ingestion import load_and_split_dataset
from src.preprocess import format_prompt, tokenize_function
from src.tokenizer_utils import get_tokenizer
from src.model_loader import load_model
from src.lora_config import get_lora_config

from peft import get_peft_model
from transformers import Trainer, TrainingArguments

# Dataset
train_ds, test_ds = load_and_split_dataset(
    "HuggingFaceH4/CodeAlpaca_20K"
)

# Format
train_ds = train_ds.map(format_prompt)

# Tokenizer
tokenizer = get_tokenizer()

# Tokenize
train_ds = train_ds.map(
    lambda x: tokenize_function(x, tokenizer),
    batched=True
)

# Labels for causal LM
train_ds = train_ds.map(
    lambda x: {"labels": x["input_ids"]}
)

# Small subset for CPU testing
train_ds = train_ds.select(range(20))

# Model
model = load_model()

# LoRA
model = get_peft_model(
    model,
    get_lora_config()
)

# Training args
training_args = TrainingArguments(
    output_dir="outputs",
    per_device_train_batch_size=1,
    num_train_epochs=1,
    max_steps=10,
    logging_steps=1,
    report_to="none"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds
)

trainer.train()