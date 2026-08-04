import sys, torch
sys.path.insert(0, "/disk/wys/AIforedu/wise-aes")
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
M = "models/Meta-Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(M); tok.pad_token = tok.eos_token
enc = tok(["Rate the essay.\n\nEssay:\nDogs are good pets. They are loyal."],
          return_tensors="pt", truncation=True, max_length=64, padding=True)

# 1) does the CausalLM (generation) forward work? (confirms weights are not corrupt)
try:
    cm = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="eager")
    cm.to("cuda")
    with torch.no_grad():
        lo = cm(**{k: v.to("cuda") for k, v in enc.items()}).logits
    print(f"CausalLM eager bf16: logits_finite={torch.isfinite(lo).all().item()} absmax={float(lo.abs().max()):.1f}", flush=True)
    del cm; torch.cuda.empty_cache()
except Exception as e:
    print(f"CausalLM ERR {type(e).__name__}: {str(e)[:140]}", flush=True)

# 2) SeqCls with eager attention
for attn in ["eager", "sdpa"]:
    try:
        m = AutoModelForSequenceClassification.from_pretrained(M, num_labels=1, torch_dtype=torch.bfloat16,
                                                               attn_implementation=attn)
        m.config.pad_token_id = tok.pad_token_id; m.to("cuda")
        e = {k: v.to("cuda") for k, v in enc.items()}
        with torch.no_grad():
            hs = m.model(**e).last_hidden_state
            lg = m(**e).logits
        print(f"SeqCls {attn}: hidden_finite={torch.isfinite(hs).all().item()} hidden_absmax={float(hs.abs().max()):.1f} "
              f"logit_finite={torch.isfinite(lg).all().item()} logit={lg.flatten().tolist()}", flush=True)
        del m; torch.cuda.empty_cache()
    except Exception as e:
        print(f"SeqCls {attn} ERR {type(e).__name__}: {str(e)[:140]}", flush=True)
