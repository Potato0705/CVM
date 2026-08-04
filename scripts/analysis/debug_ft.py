import sys, torch
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes")
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType
M = "models/Meta-Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(M); tok.pad_token = tok.eos_token
txt = "Rate the overall writing quality of the following essay.\n\nEssay:\nDogs are good pets. They are loyal and friendly. Many people love them."

def fwd(model, autocast):
    enc = tok([txt], return_tensors="pt", truncation=True, max_length=256, padding=True).to("cuda")
    with torch.no_grad():
        if autocast:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(**enc).logits
        else:
            lo = model(**enc).logits
    return lo.flatten()

for dtype, name in [(torch.bfloat16, "bf16"), (torch.float16, "fp16")]:
    m = AutoModelForSequenceClassification.from_pretrained(M, num_labels=1, torch_dtype=dtype)
    m.config.pad_token_id = tok.pad_token_id; m.to("cuda")
    lo = fwd(m, False)
    print(f"[{name}] base forward logit={lo[:2].tolist()} finite={torch.isfinite(lo).all().item()}", flush=True)
    if name == "bf16":
        m2 = get_peft_model(m, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, target_modules=["q_proj", "v_proj"]))
        print(f"[{name}] +lora forward finite={torch.isfinite(fwd(m2, False)).all().item()}", flush=True)
        for p in m2.parameters():
            if p.requires_grad: p.data = p.data.float()
        print(f"[{name}] +lora+fp32+autocast finite={torch.isfinite(fwd(m2, True)).all().item()}", flush=True)
        print(f"[{name}] score head dtype={m2.base_model.model.score.modules_to_save['default'].weight.dtype if hasattr(m2.base_model.model.score,'modules_to_save') else 'n/a'}", flush=True)
    del m; torch.cuda.empty_cache()
