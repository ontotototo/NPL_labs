import os
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
import re
import torch
import pymorphy3
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL_NAME = "ai-forever/rugpt3large_based_on_gpt2"
TARGET_WORDS = ["происходит", "отличается"]
PROMPT = (
    "Что такое шантаж, как он осуществляется и в чем его разница с торгом?\n"
    "Что такое шантаж, как он"
)

morph = pymorphy3.MorphAnalyzer()

def lemmas(text):
    words = re.findall(r"[а-яё]+", text.lower())
    return [morph.parse(word)[0].normal_form for word in words]
targets = [lemmas(word)[0] for word in TARGET_WORDS]


def check_prompt(text):
    words = lemmas(text)
    return not any(word in words for word in targets)

def check_result(text):
    words = lemmas(text)
    first, second = targets
    return first in words and second in words[words.index(first) + 1:]

def generate(model, tok, text):
    inputs = tok(text, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
        
            no_repeat_ngram_size=2,
            max_new_tokens=9,
            pad_token_id=tok.eos_token_id
        )

    return tok.decode(
        out[0, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

def main():
    if not check_prompt(PROMPT):
        raise ValueError("Промпт содержит искомые слова!")

    print("Загрузка модели...")
    tok = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(
        MODEL_NAME,
        use_safetensors=False
    )
    model.eval()

    continuation = generate(model, tok, PROMPT)

    print("\nИскомые слова:", TARGET_WORDS)
    print("\nПромпт:", PROMPT)
    print("\nПродолжение:", continuation)
    print("\nУсловие выполнено:", check_result(continuation))
if __name__ == "__main__":
    main()
