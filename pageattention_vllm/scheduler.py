from collections import deque

from sequence import signal_out

class  Scheduler:
    def __init__(self, cache, max_seqs):
        self.cache, self.max_seqs = cache, max_seqs
        self.waiting, self.running = deque(), []
        self.finished_and_cached = []#这个列表存在是为了有缓存需求的请求，若之后没有做请求配对的想法可以删掉
        self.rejected = []


    def add(self, seq):
        self.waiting.append(seq)

    def try_admit(self):
        """continuous batching 的入口: """
        avail = self.cache.num_free_blocks + self.cache.num_evict_blocks
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            #无缓存的裸序列
            if seq.num_cached == 0:
                blocks, keys, matched = self.cache.try_prefix_match(seq.tokens, seq.cache_scope)
                need = -(-len(seq.tokens) // self.cache.block_size) - len(blocks)
                #清理超长序列
                if need > self.cache.total_block_num:
                    self.waiting.remove(seq)
                    if not seq.keep_cache and seq.seq_id in self.cache.tables:
                        self.cache.free_seq(seq.seq_id)
                        seq.num_cached = 0
                        seq.block_keys.clear()
                    seq.finished = True
                    self.rejected.append(seq)
                    continue
                if need > avail:
                    break
                avail -= need
                self.cache.add_seq(seq.seq_id)
                self.cache.sure_prefix_match(blocks)
                self.cache.tables[seq.seq_id] = blocks
                seq.block_keys = keys
                self.cache.ensure_pages(seq.seq_id, len(seq.tokens))
                seq.num_cached = matched
            #有缓存的resume序列
            else:
                need = -(-len(seq.tokens) // self.cache.block_size) - len(self.cache.tables[seq.seq_id])
                #清理超长序列
                if need > self.cache.total_block_num:
                    self.waiting.remove(seq)
                    if not seq.keep_cache and seq.seq_id in self.cache.tables:
                        self.cache.free_seq(seq.seq_id)
                        seq.num_cached = 0
                        seq.block_keys.clear()
                    seq.finished = True
                    self.rejected.append(seq)
                    continue
                if need > avail:
                    break
                avail -= need
                self.cache.ensure_pages(seq.seq_id, len(seq.tokens))
                self.finished_and_cached.remove(seq)
            seq = self.waiting.popleft()
            self.running.append(seq)

    def schedule(self):
        need = 0
        #正在running的序列是decode和chunked prefill的序列，已经进行了prefix了，所以所有的running添加接口都要保证prefix
        for s in self.running:
            need += -(-len(s.tokens) // self.cache.block_size) - len(self.cache.tables[s.seq_id])
        #如果正在running需要的块不够就开踢，一直踢到够为止
        while self.cache.num_free_blocks + self.cache.num_evict_blocks < need:
            reduce = self.preempt()
            if not reduce:break
            need -= reduce
        for s in self.running:
            self.cache.ensure_pages(s.seq_id, len(s.tokens))
        self.try_admit()
        #若这个时候running里面没有序列，而waiting里有，说明完成序列的cache占用的太多了
        while not self.running and self.waiting:
            self.preempt()
            self.try_admit()
        #显示保证没有序列在waiting里时是返回None
        #这个保证一直成立，只有在出现破坏性的bug或逻辑重构时才会用到这个契约来进行提醒
        if not self.running:
            assert not self.waiting, "running 为空但 waiting 非空"
            return None

        return self.running

    def preempt(self):
        #不用len(self.running)>=1是因为最后一个序列可能是超max_num_blocks了，这个序列必须被
        #踢出去，不然到了ensure_pages也会因为页不够而抛出异常
        #最后running里面就会为空，schedule会直接跳到try_admit
        #在try_admit里会处理那个超num_blocks序列
        if self.finished_and_cached:
            seq = self.finished_and_cached.pop()
            ret = 0
        else:
            assert len(self.running) > 0,"running序列为空"
            seq = self.running.pop()
            ret = -(-len(seq.tokens) // self.cache.block_size) - len(self.cache.tables[seq.seq_id])
            self.waiting.appendleft(seq)
        self.cache.free_seq(seq.seq_id)
        seq.num_cached = 0
        seq.block_keys.clear()
        return ret

    def take_rejected(self):
        """只有在context设置的比memory pool大的时候才会用到这个函数
        清理cache已经在try_admit里进行过了，返回拒绝列表和reason"""
        ret, self.rejected = self.rejected, []
        return ret, "context out of memory pool"
    
    def cancel_requested(self):
        """只进行缓存清理，不设置finish和reason,返回清理列表和reason"""
        ret = []
        #finish_and_cached在现有的架构里会一直为空，这里就不遍历它
        for s in [s for s in self.running if s.cancel_requested]:
            ret.append(s)
            self.running.remove(s)
            if s.seq_id in self.cache.tables:
                self.cache.free_seq(s.seq_id)
                s.num_cached = 0
                s.block_keys.clear()
            
        for s in [s for s in self.waiting if s.cancel_requested]:
            ret.append(s)
            self.waiting.remove(s)
            if s.seq_id in self.cache.tables:
                self.cache.free_seq(s.seq_id)
                s.num_cached = 0            
                s.block_keys.clear()

        return ret, "canceled"
    
    def drop_finished(self):
        """回合结束 != 序列销毁: 普通序列还块出系统; 会话序列(keep_cache)只离开
        running(让run_until_done能停), 页表原地保留等下一轮resume"""
        ret = []
        for s in [s for s in self.running if s.finished]:
            self.running.remove(s)
            ret.append(s)
            if not s.keep_cache:
                self.cache.free_seq(s.seq_id)
                s.num_cached = 0
                s.block_keys.clear()
            else:
                self.finished_and_cached.append(s)
        return ret