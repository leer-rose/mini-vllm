from engine import MiniConfig, MiniVLLM
cfg = MiniConfig()
eng = MiniVLLM(cfg)

# ① B=1: greedy 必须和 HF generate 逐 token 全等
prompt = "介绍一下长城。"
mine  = eng.generate([prompt], max_new_tokens=320)[0]
enc   = eng.tokenizer(prompt, return_tensors="pt").to(eng.cfg.device)
ref   = eng.model.generate(**enc, max_new_tokens=320, do_sample=False,repetition_penalty=1.0)
ref_s = eng.tokenizer.decode(ref[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
assert mine == ref_s, f"\nmine={mine!r}\n ref={ref_s!r}"