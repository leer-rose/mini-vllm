from engine import MiniConfig, MiniVLLM
cfg = MiniConfig()
eng = MiniVLLM(cfg)

# ① B=1: greedy 必须和 HF generate 逐 token 全等
# 两边都必须套同一份 chat template，否则比的是两个不同的 prompt
prompt = "介绍一下长城。"
mine  = eng.generate([prompt], max_new_tokens=320)[0]
enc   = eng.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, enable_thinking=cfg.enable_thinking,
            return_tensors="pt", return_dict=False).to(eng.cfg.device)
ref   = eng.model.generate(input_ids=enc, max_new_tokens=320, do_sample=False,repetition_penalty=1.0)
ref_s = eng.tokenizer.decode(ref[0][enc.shape[1]:], skip_special_tokens=True)
assert mine == ref_s, f"\nmine={mine!r}\n ref={ref_s!r}"