from src.model_loader import load_model
from src.lora_config import get_lora_config

from peft import get_peft_model

model=load_model()

lora_config= get_lora_config()

model=get_peft_model(
    model,
    lora_config
)
model.print_trainable_parameters()