from src.model_loader import load_model
from src.tokenizer_utils import get_tokenizer
from src.infer import generate

model = load_model()
tokenizer = get_tokenizer()

prompt = "Write a Python function to reverse a string"

response = generate(
    model,
    tokenizer,
    prompt
)

print(response)