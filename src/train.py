from transformers import Trainer

def train_model(trainer):
    trainer.train()
    trainer.save_model("outputs/final_model")