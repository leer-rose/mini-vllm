import asyncio
class StopChecker:
    def __init__(self, stop):
        self.stops = [s for s in stop if s] if stop else [] # 空串直接过滤/拒绝
        self.max_len = max((len(s) for s in self.stops), default=0) #防空列表报错
        self.use_tool = False
        self.tool_pos = 0

    def find(self, text, old_len):
        """text: 截止本步的全部生成文本; old_len: 上一步的长度。
        返回最早匹配的起始索引，没有则 None。"""
        window = max(0, old_len - self.max_len + 1)  # 匹配起点不可能更早
        best = None
        for s in self.stops:
            i = text.find(s, window)
            if i != -1 and (best is None or i < best):
                best = i
        return best

    def check(self, s, new_text):
        """engine.step 里，产出 token k 之后："""
        old_len = len(s.output_text)
        s.output_text += new_text

        hit = self.find(s.output_text, old_len) if self.stops else None
        marker = "<tool_call>"
        tool = s.output_text.find(marker,max(0, old_len - len(marker) + 1))

        if tool != -1 and not self.use_tool:
            self.use_tool = True
            self.tool_pos = tool

        #如果有tool调用，就攒buffer，等结束
        if not self.use_tool:
            if hit is not None:
                s.output_text = s.output_text[:hit]   # 截掉 stop 及其后
                s.finished = True
                s.finish_reason = "stop"
                delta = s.output_text[s.emitted:]     # 剩余安全文本全量放行
            elif s.finished:                          # EOS/length 结束，无保留地 flush
                self.emit_upto(s)     #正常结束也放行全部安全文本
                return
            else:
                safe = max(len(s.output_text) - (self.max_len - 1), s.emitted)
                delta = s.output_text[s.emitted:safe] # 只放行滞留区之前的部分

            if delta:
                if s.out is not None:
                    try:
                        s.out.put_nowait(delta)
                    #取消慢客户端
                    except asyncio.QueueFull:
                        s.error = "queuefull"
                        s.finish_reason = "length"
                        s.finished = True #交给drop_finished处理，cancel只用于客户端的取消
            s.emitted += len(delta)
        #若在工具调用之后出现了stop，只截断不放行，放行在tool清洗过后
        else:
            if hit is not None:
                s.output_text = s.output_text[:hit]   # 截掉 stop 及其后
                s.finished = True
                s.finish_reason = "stop"

    def emit_upto(self, seq):
        """只发射 [seq.emitted, end) 中尚未发送的文本。多次调用也不会重复发送"""
        end = max(seq.emitted, len(seq.output_text))

        delta = seq.output_text[seq.emitted:end]

        if delta and seq.out is not None:
            seq.out.put_nowait(delta)

        seq.emitted = end
