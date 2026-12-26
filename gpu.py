"""Optional CUDA QLoRA training. Requires a compatible bitsandbytes installation."""
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig, AutoTokenizer
from sklearn.model_selection import train_test_split
from run import data, MODEL, score


def train():
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA device")
    torch.manual_seed(17)
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
                             llm_int8_skip_modules=["classifier"])
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3, quantization_config=cfg, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", target_modules=["query", "value"],
                                              r=8, lora_alpha=16))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    x, y = zip(*data())
    train_ids, test_ids = train_test_split(list(range(len(x))), test_size=.25, random_state=17, stratify=y)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0015)
    def batch(ids):
        return tokenizer([x[i] for i in ids], truncation=True, padding=True,
                         max_length=96, return_tensors="pt").to("cuda")
    model.train()
    for _ in range(5):
        for ids in torch.tensor(train_ids)[torch.randperm(len(train_ids))].split(16):
            opt.zero_grad()
            loss = model(**batch(ids), labels=torch.tensor([y[i] for i in ids], device="cuda")).loss
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(**batch(ids)).logits.argmax(1) for ids in torch.tensor(test_ids).split(16)])
    print(score([y[i] for i in test_ids], preds.cpu().numpy()))


if __name__ == "__main__":
    train()
