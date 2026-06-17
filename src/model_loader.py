from transformers import AutoModelForCausalLM
def load_model(model_name="facebook/opt-125m"):
    model=AutoModelForCausalLM.from_pretrained(
        model_name
    )
    return model