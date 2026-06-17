from src.model_loader import load_model

model = load_model()

print(type(model))
print(model.config.model_type)
print(model.num_parameters())