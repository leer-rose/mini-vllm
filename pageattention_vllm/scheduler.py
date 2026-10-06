from collections import deque

class  Scheduler:
    def __init__(self, cache, max_seqs):
        self.cache, self.max_seqs = cache, max_seqs
        self.waiting, self.running = deque(), []

    def add(self, seq):
        self.waiting.append(seq)

    def try_admit(self):
        """continuous batching 的入口: 谁完成就补谁, running里的序列丝毫不受打扰
        不变量: waiting里永远是裸序列(num_cached=0, 无页表, tokens==prompt),
        所以need按整条prompt预留; 跑过推理的序列住在running里, 由schedule()的
        ensure_pages增量补页"""
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            need = (len(seq.tokens) + self.cache.block_size - 1) // self.cache.block_size
            if need > self.cache.num_free_blocks:
                break
            seq = self.waiting.popleft()
            self.cache.add_seq(seq.seq_id)
            self.running.append(seq)

    def schedule(self):
        self.try_admit()
        for s in self.running:
            self.cache.ensure_pages(s.seq_id, len(s.tokens))
        return self.running

    def resume(self, seq):
        """会话第二轮直接回running: 页表还在, 不走_try_admit那条裸序列通道"""
        assert seq.seq_id in self.cache.tables
        self.running.append(seq)

    def drop_finished(self):
        """回合结束 != 序列销毁: 普通序列还块出系统; 会话序列(keep_cache)只离开
        running(让run_until_done能停), 页表原地保留等下一轮resume"""
        for s in [s for s in self.running if s.finished]:
            self.running.remove(s)
            if not s.keep_cache:
                self.cache.free_seq(s.seq_id)