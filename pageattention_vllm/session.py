from sequence import Sequence

class Session:
    """Qwen2模板是追加式的: 每条消息渲染成 <|im_start|>role\\ncontent<|im_end|>\\n"""
    TURN_TPL = "<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, engine, system_prompt=None):
        self.engine, self.messages = engine, []
        self.seq = None
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def chat(self, user_text) -> str:
        if self.seq is None:
            messages = self.messages + [{"role": "user", "content": user_text}]
            ids = self.engine.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            self.seq = Sequence(tokens=list(ids), keep_cache=True)
            self.engine.scheduler.add(self.seq)
        else:
            delta = self.TURN_TPL.format(content=user_text)
            ids = self.engine.tokenizer(delta, add_special_tokens=False)["input_ids"]
            self.seq.tokens.extend(ids)
            self.engine.scheuler.resume(self.seq)
        self.engine.run_until_done()
        answer = self.engine.tokenizer.decode(self.seq.output_ids, skip_special_tokens=True)
        self.seq.output_ids.clear()
        self.messages += [{"role": "user", "content": user_text},
                          {"role": "assistant", "content": answer}]
        return answer

    def close(self):
        """会话结束才真正还块; 活着的会话一直占着自己的页(这正是'上下文还在cache里'的含义)"""
        if self.seq is not None and self.seq.seq_id in self.engine.cache.tables:
            self.engine.cache.free_seq(self.seq.seq_id)