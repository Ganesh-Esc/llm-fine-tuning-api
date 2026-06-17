from src.tokenizer_utils import get_tokenizer 
tokenizer = get_tokenizer()

print("Pad Token :",tokenizer.pad_token)
print("EOS Token :",tokenizer.eos_token)

sample="Hello World"

tokens = tokenizer(sample)

print(tokens)