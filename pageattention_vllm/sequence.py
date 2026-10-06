#用于管理每个sequence的数据结构
import itertools
from dataclasses import dataclass, field

seq_counter = itertools.count()#全局计数器，每一次next就会使变量加一

@dataclass
class Sequence:
    tokens: list #完整的token流
    num_cached: int = 0
    output_ids: list = field(default_factory=list)#用list=[]会出现所有实例的output_ids都会指向同一个list
    finished: bool = False
    seq_id: int = field(default_factory=lambda: next(seq_counter))
    keep_cache: bool = False

    @property
    def num_pending(self) -> int:
        return len(self.tokens) - self.num_cached