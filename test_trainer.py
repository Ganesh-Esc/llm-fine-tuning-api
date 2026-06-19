from src.data_ingestion import load_and_split_dataset
from src.preprocess import format_prompt, tokenize_function
from src.tokenizer_utils import get_tokenizer

from src.model_loader import load_model
from src.lora_config import get_lora_config
from peft import get_peft_model

from src.trainingargs import get_training_args
from src.trainer_builder import build_trainer

train_ds, _ = load_and_split_dataset(
    "HuggingFaceH4/CodeAlpaca_20K"
)

train_ds = train_ds.map(format_prompt)

tokenizer = get_tokenizer()

train_ds = train_ds.map(
    lambda x: tokenize_function(x, tokenizer)
)

model = load_model()

model = get_peft_model(
    model,
    get_lora_config()
)

args = get_training_args()

trainer = build_trainer(
    model,
    args,
    train_ds,
    tokenizer
)

print(type(trainer))