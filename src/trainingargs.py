from transformers import TrainingArguments

def get_training_args():
    return TrainingArguments(
        output_dir="outputs",
        per_device_train_batch_size=1,
        num_train_epochs=1,
        logging_steps=10,
        save_steps=10,
        max_steps=10,
        report_to="mlflow"
    )