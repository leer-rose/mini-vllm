from sequence import Sequence, SamplingParams
import asyncio
import torch
from cache_hashkey import DEFAULT_CACHE_SCOPE

# Qwen3 的 chat template 是"追加"式的：每条消息渲染成 <|im_start|>role\ncontent<|im_end|>\n，
# 生成前再补一轮 assistant 前缀。
TURN_PREFIX = "<|im_end|>\n<|im_start|>user\n"
# 思考开着时，assistant 前缀就停在 '\n'，后面的  ...  </think> ... 由模型自己生成
TURN_SUFFIX_THINK_ON = "<|im_end|>\n<|im_start|>assistant\n"
# 关掉思考时，模板会替我们写入一个空的思考块，前缀必须带上它才能和官方渲染对齐
TURN_SUFFIX_THINK_OFF = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def split_thinking(text):
    """把 Qwen3 的输出拆成 (思考, 回答)。开思考时形如 `...\\n</think>\\n\\n答案`。

    <think>/</think> 是普通 token(151667/151668)，不是 special token，
    所以 skip_special_tokens=True 不会把它们吃掉，可以放心按字符串拆。
    """
    if "</think>" not in text:
        # 思考还没写完就撞到 max_new_tokens / context 上限：把半截思考交出去，回答留空
        if "<think>" in text:
            return text.split("<think>", 1)[1].strip("\n"), ""
        return "", text
    reasoning, answer = text.split("</think>", 1)
    return reasoning.removeprefix("<think>").strip("\n"), answer.lstrip("\n")


class Session:
    """Qwen3 多轮会话。

    第一轮走 apply_chat_template 渲染完整前缀；之后每轮只把
    "<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n"
    这段增量接在 token 流后面，前面所有 token 的 KV 就能原地复用。

    有一处和官方模板的已知差异：官方在渲染**历史** assistant 回合时会把思考块删掉
    （只留回答），而这里走追加路线，思考块已经写进了 KV cache，收不回来。想让历史里
    也去掉思考，只能每轮从头重渲染，那等于放弃前缀缓存。
    """

    def __init__(self, engine, temperature = 0.0, top_k = 10, top_p = 0.9,
                 repetition_penalty = 1.1, presence_penalty = 0.0,
                 frequency_penalty = 0.0, stop = None,
                   seed = None, logprobs = None, system_prompt=None,
                   enable_thinking = None, max_new_tokens = None, max_input_tokens = None):
        self.engine, self.messages = engine, []
        self.seq = None
        self.last_reasoning = ""
        # 不传就跟随引擎配置
        self.enable_thinking = (engine.cfg.enable_thinking if enable_thinking is None
                                else enable_thinking)
        max_new_t = max_new_tokens if max_new_tokens is not None else self.engine.cfg.max_new_tokens
        max_input_t = max_input_tokens if max_input_tokens is not None else self.engine.cfg.max_input_tokens
        self.spam = SamplingParams(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            stop=list(stop) if stop else [],
            seed=seed,
            logprobs=logprobs,
            max_new_tokens=max_new_t,
            max_input_tokens=max_input_t,
        )
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def add_request(self, user_text, *, stream=False):
        if self.seq is not None and not self.seq.finished:
            raise RuntimeError("上一轮请求尚未完成")

        old_len = len(self.seq.tokens) if self.seq is not None else 0
        if self.seq is None:
            ids = self.engine.tokenizer.apply_chat_template(
                self.messages + [{"role": "user", "content": user_text}], tokenize=True, add_generation_prompt=True,
                enable_thinking=self.enable_thinking, return_dict=False)
        else:
            # 不用 str.format：user_text 里出现花括号也不会炸
            suffix = (TURN_SUFFIX_THINK_ON if self.enable_thinking
                      else TURN_SUFFIX_THINK_OFF)
            ids = self.engine.tokenizer(TURN_PREFIX + user_text + suffix,
                                        add_special_tokens=False)["input_ids"]
        
        if len(ids) > self.spam.max_input_tokens:
            return "prompt too long"
        if old_len + len(ids) + self.spam.max_new_tokens > self.engine.cfg.context:
            return "output may out of context"
        self.messages.append({"role": "user", "content": user_text})

        if self.seq is None:
            self.seq = Sequence(tokens=list(ids), keep_cache=True, sp = self.spam)
            #若有frequency_penalty才创建count_seen_tokens
            if self.seq.sp.frequency_penalty:
                self.seq.count_seen_tokens = torch.bincount(torch.tensor(self.seq.tokens, device=self.engine.cfg.device),
                                    minlength=self.engine.vocab_size)
            #不直接进行count_seen_tokens的bool复用是因为之后step每一步都要进行bool转换开销大
            if self.seq.sp.repetition_penalty != 1.0 or self.seq.sp.presence_penalty:
                self.seq.seen_tokens = torch.zeros(
                            self.engine.vocab_size, dtype=torch.bool, device=self.engine.cfg.device
                        )
                self.seq.seen_tokens[
                    torch.tensor(self.seq.tokens, device=self.engine.cfg.device)
                ] = True
        else:
            self.seq.tokens.extend(ids)
            if self.seq.count_seen_tokens is not None:
                self.seq.count_seen_tokens += torch.bincount(torch.tensor(ids, device=self.engine.cfg.device),
                                    minlength=self.engine.vocab_size)
            if self.seq.seen_tokens is not None:
                self.seq.seen_tokens[torch.tensor(ids, device=self.engine.cfg.device)] = True

        self.engine.submit(self.seq, stream=stream, cache_scope=DEFAULT_CACHE_SCOPE)
        return None

    async def stream_answer(self):
        if self.seq is None or self.seq.out is None:
            raise RuntimeError("请先用 add_request(..., stream=True) 提交请求")

        while True:
            token = await self.seq.out.get()
            if token is None:
                self.answer()#将tokens加入messages中
                return
            yield token

    async def get_answer(self):
        if self.seq is None or self.seq.done is None:
            raise RuntimeError("还没有提交请求")

        await self.seq.done.wait()
        return self.answer()

    def answer(self):
        raw = self.engine.tokenizer.decode(self.seq.output_ids, skip_special_tokens=True)
        self.seq.output_ids.clear()
        self.last_reasoning, answer = split_thinking(raw)
        # 存原始输出：模板遇到含 </think> 的 content 会自己拆出 reasoning_content
        self.messages.append({"role": "assistant", "content": raw})
        return answer
    
    def cancel(self):
        """中途取消会话"""
        if self.seq is not None:
            self.seq.finish_reason = "canceled"
            self.engine.cancel(self.seq)
