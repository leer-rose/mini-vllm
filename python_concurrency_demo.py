"""Python 并发入门 demo —— 面向 C++ 背景，对照本项目的 mini-vLLM。

跑法:
    python python_concurrency_demo.py            # 按顺序跑全部
    python python_concurrency_demo.py gil        # 只跑一节
    可选: gil / pipeline / asyncio / futures / bench / all

先看这张对应表，后面每一节都围绕它展开
-------------------------------------
Python                     C++ 里对应的东西                 最容易踩的差异
threading.Thread           std::thread                     默认不并行(受 GIL 限制), 只适合 I/O 或会释放 GIL 的 C 扩展
queue.Queue                std::mutex + 条件变量            自带锁且线程安全, 不要自己造
threading.Lock             std::mutex                      没有 RAII, 用 with 语句
asyncio                    事件循环(libuv 这类) + 协程       单线程; 只有 await 处让出, 不会抢占
concurrent.futures         std::async / 线程池              线程池同样受 GIL 限制
multiprocessing            std::thread + 独立地址空间        真并行, 代价是 pickle 序列化 + 进程启动开销

一句话总结这套心智模型:
    GIL       = 一把全局大锁, 保证同一时刻只有一个线程在执行 Python 字节码;
                但 C 扩展(numpy/torch/hashlib)在长计算里可以主动放锁, 放了就真并行。
    线程      = 适合"等"(I/O、网络、磁盘), 不适合"算"(纯 Python 计算)。
    协程      = 单线程内的协作式调度, 适合海量并发连接, 不适合 CPU 密集。
    进程      = 唯一能跑满多核做纯 Python 计算的方式, 但通信要序列化。
"""

import asyncio #协程
import hashlib
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

N_WORKERS = 4
UNIT = 0.03          # pipeline 一节里"一个 step"的模拟耗时, 单位秒


# ---------------------------------------------------------------- 小工具

def _header(title):
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


def _run_seq(fn, items):
    """串行基线: 逐个调用, 返回总耗时。"""
    t = time.perf_counter()
    for it in items:
        fn(it)
    return time.perf_counter() - t


def _run_threads(fn, items, n=N_WORKERS):
    """线程池并发: map 会自动把 items 分发给 n 个线程, 并等全部完成。"""
    t = time.perf_counter()
    #池里最多同时运行 n 个工作线程，任务由这 n 个线程轮流领取执行
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(fn, items))
        #对 items 中每个元素，提交一个任务 fn(item) 到线程池
        #并发执行 fn 处理每个 item，并按输入顺序返回结果列表。ex.map(...) 返回的是惰性迭代器，不会立即执行/收集结果
    return time.perf_counter() - t


def _report(name, seq, par, n=N_WORKERS):
    print(f"  {name:<30} 串行 {seq * 1000:7.1f} ms | 并发 {par * 1000:7.1f} ms | "
          f"加速比 {seq / par:5.2f}x (线程数 {n})")


# ---------------------------------------------------------------- 1. GIL

def _py_cpu(n):
    """纯 Python 计算: 每一行都要持有 GIL 才能执行。"""
    s = 0
    for i in range(n):
        s += i * i
    return s


def _hash_work(seed):
    """C 扩展计算: hashlib 在底层算哈希时会释放 GIL, 和 torch 的 CUDA kernel 同理。"""
    buf = bytes([seed & 0xFF]) * (8 << 20)#创建一个长度为 1 的 bytes 对象，内容是那个单字节
    h = hashlib.sha256()
    for _ in range(8):
        h.update(buf)
    return h.digest()[0]


def demo_gil():
    _header("1. GIL: Python 线程到底能不能并行")
    gil_on = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"  当前解释器: Python {sys.version.split()[0]}  GIL 启用: {gil_on}  逻辑核: {os.cpu_count()}")
    print("  (若 GIL 为 False 说明用的是 free-threading 构建, 下面的第一组数字会不同)")

    # 预热: 第一次执行会触发字节码特化和缓存填充, 不先跑一次会把"最先测的那组"测偏
    # (这正是 benchmark 里要丢 warmup 步的原因, 见 minivllm_guide.md §6.4)
    _py_cpu(200_000)
    _hash_work(0)

    # 1a 纯 Python 计算: 线程拿不到并行, 反而有调度开销
    items = [2_000_000] * N_WORKERS
    seq = _run_seq(_py_cpu, items)
    par = _run_threads(_py_cpu, items)
    print("\n  [纯 Python 计算: sum(i*i)]")
    _report("4 个计算任务", seq, par)
    print("  -> 加速比 ≈1.0 甚至 <1。线程之间在抢同一把 GIL, 只多了切换成本。")

    # 1b 会释放 GIL 的 C 扩展: 真并行
    items = list(range(N_WORKERS))
    seq = _run_seq(_hash_work, items)
    par = _run_threads(_hash_work, items)
    print("\n  [C 扩展计算: sha256 128 MiB]")
    _report("4 个哈希任务", seq, par)
    print("  -> 明显加速。因为 hashlib 在 C 层释放了 GIL。")
    print("     torch 的 CUDA kernel 也是这种: Python 线程发起 kernel 后放锁, GPU 自己跑。")

    # 1c I/O 等待: 线程的经典用武之地
    def _io_wait(i, delay=0.15):
        time.sleep(delay)
        return i

    items = list(range(4))
    seq = _run_seq(_io_wait, items)
    par = _run_threads(_io_wait, items)
    print("\n  [I/O 等待: sleep 150ms]")
    _report("4 个 I/O 任务", seq, par)
    print("  -> ≈4x。等待时不持有 GIL, 所以线程数就是并发数。")


# ---------------------------------------------------------------- 2. 线程 + 队列

COSTS = [6, 6, 6, 6, 1, 1, 1, 1]     # 8 个请求, 每个需要多少个 "step" 才能跑完


def _worker_static(chunk):
    for c in chunk:
        time.sleep(c * UNIT)


def _worker_dynamic(q, done):
    while True:
        c = q.get()
        if c is None:                 # 哨兵值, 用来通知线程退出
            q.task_done()
            return
        time.sleep(c * UNIT)          # 模拟这个请求跑完需要的计算
        done.append(c)
        q.task_done()


def demo_pipeline():
    _header("2. threading + queue.Queue: 生产者/消费者, 以及 continuous batching 为什么快")

    # 2a 静态切分: 先把请求固定分给两个线程, 然后各自跑到底
    split = len(COSTS) // 2
    t = time.perf_counter()
    ts = [threading.Thread(target=_worker_static, args=(COSTS[:split],)),
          threading.Thread(target=_worker_static, args=(COSTS[split:],))]
    for x in ts:
        x.start()
    for x in ts:
        x.join()
    t_static = time.perf_counter() - t
    print(f"  请求耗时(单位 step): {COSTS}")
    print(f"  [静态切分] 线程0 拿到 {COSTS[:split]} = {sum(COSTS[:split])} 步, "
          f"线程1 拿到 {COSTS[split:]} = {sum(COSTS[split:])} 步")
    print(f"             总耗时 {t_static * 1000:6.1f} ms  <- 被最长的那个 chunk 拖住")

    # 2b 动态领取: 谁空了谁去队列里拿下一个
    q, done = queue.Queue(), []
    t = time.perf_counter()
    ts = [threading.Thread(target=_worker_dynamic, args=(q, done)) for _ in range(2)]
    for x in ts:
        x.start()
    for c in COSTS:
        q.put(c)
    for _ in ts:
        q.put(None)                   # 每个 worker 一个退出信号
    for x in ts:
        x.join()
    t_dynamic = time.perf_counter() - t
    print(f"  [动态领取] 8 个请求放进 queue, 两个 worker 谁空谁取")
    print(f"             总耗时 {t_dynamic * 1000:6.1f} ms  <- 短请求填满了长请求留下的空档")
    print(f"             加速比 {t_static / t_dynamic:.2f}x")
    print("  -> 这就是 continuous batching 的收益来源: 不让一个长序列占用整个 batch 的槽位。")
    print("     真实引擎里甚至不需要 worker 线程: 一个 event loop / 一个 step 同时推进所有序列。")


# ---------------------------------------------------------------- 3. asyncio

async def _io_call(i, delay=0.15):
    await asyncio.sleep(delay)        # 关键: 让出控制权, 事件循环转去跑别人
    return f"resp{i}"


async def _stream_tokens(n=6):
    """异步生成器: 每来一个 token 就 yield —— 这就是 SSE streaming 的写法。"""
    for i in range(n):
        await asyncio.sleep(0.02)
        yield f"tok{i}"


async def _asyncio_inner():
    # 3a gather: 并发发起, 总耗时 ≈ 最慢的那个, 而不是求和
    t = time.perf_counter()
    res = await asyncio.gather(*[_io_call(i) for i in range(5)])
    dt = time.perf_counter() - t
    print(f"  [gather] 5 个 150ms 的请求并发: {dt * 1000:.1f} ms "
          f"(串行会是 750ms)  ->  {res[:2]} ...")

    # 3b asyncio.Queue: 同样的生产者/消费者, 但跑在单线程里
    q, out = asyncio.Queue(), []

    async def worker(name):
        while True:
            item = await q.get()
            if item is None:
                return
            await asyncio.sleep(0.05)
            out.append(f"{name}:{item}")

    workers = [asyncio.create_task(worker(f"w{i}")) for i in range(3)]
    for i in range(7):
        q.put_nowait(i)
    for _ in workers:
        q.put_nowait(None)
    t = time.perf_counter()
    await asyncio.gather(*workers)
    dt = time.perf_counter() - t
    print(f"  [Queue] 7 个 50ms 任务 / 3 个 worker: {dt * 1000:.1f} ms "
          f"(ceil(7/3)*50 ≈ 150ms)  完成 {len(out)} 个")

    # 3c 流式消费: 记录"第一个 token 什么时候到" 就是 TTFT
    t0 = time.perf_counter()
    first = None
    n = 0
    async for tok in _stream_tokens(6):
        if first is None:
            first = time.perf_counter() - t0
        n += 1
    total = time.perf_counter() - t0
    print(f"  [stream] TTFT {first * 1000:.1f} ms, 总共 {n} 个 token, "
          f"{total * 1000:.1f} ms, TPOT {(total - first) / (n - 1) * 1000:.1f} ms")

    # 3d 最大的坑: 在协程里调用同步阻塞函数, 整个循环停摆
    async def _bad():
        time.sleep(0.05)              # 故意写错: 换成 await asyncio.sleep 才对

    t = time.perf_counter()
    await asyncio.gather(*[_bad() for _ in range(4)])
    dt_bad = time.perf_counter() - t

    async def _good():
        await asyncio.sleep(0.05)

    t = time.perf_counter()
    await asyncio.gather(*[_good() for _ in range(4)])
    dt_good = time.perf_counter() - t

    t = time.perf_counter()
    await asyncio.gather(*[asyncio.to_thread(time.sleep, 0.05) for _ in range(4)])
    dt_thread = time.perf_counter() - t

    print(f"  [阻塞坑] 4 个协程里直接 time.sleep(50ms): {dt_bad * 1000:.1f} ms <- 全串行了")
    print(f"           改成 await asyncio.sleep(50ms):  {dt_good * 1000:.1f} ms")
    print(f"           阻塞代码用 asyncio.to_thread 包一层: {dt_thread * 1000:.1f} ms")
    print("  -> 协程只有遇到 await 才会让出。同步阻塞函数不会让出, 等于把整个 event loop 冻结。")


def demo_asyncio():
    _header("3. asyncio: 单线程事件循环 + 协作式调度")
    asyncio.run(_asyncio_inner())


# ---------------------------------------------------------------- 4. futures / 进程

def demo_futures():
    _header("4. concurrent.futures: 线程池 vs 进程池")

    # 4a I/O: 线程池足够
    def _io_wait(i):
        time.sleep(0.1)
        return i

    items = list(range(8))
    seq = _run_seq(_io_wait, items)
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_io_wait, items))
    par = time.perf_counter() - t
    print("\n  [I/O 密集: 8 个 100ms 任务]")
    _report("线程池 8 线程", seq, par, 8)

    # 4b CPU: 进程池才有真并行, 代价是序列化
    items = [2_000_000] * 8
    seq = _run_seq(_py_cpu, items)
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        list(ex.map(_py_cpu, items))
    par = time.perf_counter() - t
    print("\n  [CPU 密集: 8 个 sum(i*i) 任务]")
    _report("进程池 4 进程", seq, par)
    print("  -> 每个进程有自己的 GIL, 所以能跑满多核。")
    print("     注意: 函数和参数都必须可 pickle (所以 _py_cpu 定义在模块顶层),")
    print("           且进程启动本身有开销, 小任务下可能反而更慢。")


# ---------------------------------------------------------------- 5. 压测客户端

class SimEngine:
    """极简 continuous batching 模拟器, 只为演示客户端怎么编排、指标怎么算。

    真实引擎是"一个 step 同时推进所有在跑的序列"; 这里用每 tick 前进一个 token 来近似。
    这里的数字是模拟值, 不是你的 mini-vLLM 的真实性能。
    """

    def __init__(self, max_batch=4, step_s=0.003):
        self.max_batch = max_batch
        self.step_s = step_s
        self.waiting = []             # [(rid, remaining, out_queue)]
        self.active = []
        self._wake = asyncio.Event()
        self._ticker = None

    def start(self):
        self._ticker = asyncio.create_task(self._run())

    async def stop(self):
        self._ticker.cancel()
        try:
            await self._ticker
        except asyncio.CancelledError:
            pass

    def submit(self, rid, n_tokens):
        """非阻塞提交: 返回一个队列, 每来一个 token 就往里放一个数。"""
        out = asyncio.Queue()
        self.waiting.append((rid, n_tokens, out))
        self._wake.set()
        return out

    async def _run(self):
        while True:
            # 准入: 有空位就从等待队列头部放进来 —— 和 scheduler 的 prefetch 一个思路
            while self.waiting and len(self.active) < self.max_batch:
                self.active.append(self.waiting.pop(0))
            if not self.active:
                self._wake.clear()
                await self._wake.wait()      # 没活干就睡, 不要忙等
                continue
            await asyncio.sleep(self.step_s) # 这一步的 "GPU 时间"
            still = []
            for rid, remaining, out in self.active:
                remaining -= 1
                await out.put(remaining)     # 无界队列, 立即返回
                if remaining > 0:
                    still.append((rid, remaining, out))
            self.active = still


async def _client(engine, rid, n_tokens):
    t0 = time.perf_counter()
    out = engine.submit(rid, n_tokens)
    stamps = []
    while len(stamps) < n_tokens:
        await out.get()
        stamps.append(time.perf_counter())
    return t0, stamps


async def _bench_inner(B, n_tokens=16, max_batch=4):
    engine = SimEngine(max_batch=max_batch)
    engine.start()
    t0 = time.perf_counter()
    results = await asyncio.gather(*[_client(engine, i, n_tokens) for i in range(B)])
    elapsed = time.perf_counter() - t0
    await engine.stop()

    ttft = [(s[0] - t) for t, s in results]
    tpot = [(s[-1] - s[0]) / max(1, len(s) - 1) for _, s in results]
    throughput = (B * n_tokens) / elapsed
    return elapsed, throughput, sum(ttft) / B, sum(tpot) / B


def demo_bench():
    _header("5. 压测客户端: 用 asyncio 编排并发并计算 TTFT / TPOT")
    print("  (下面是模拟引擎, 数字只用来演示怎么算指标, 不是真实性能)")
    print(f"  max_batch=4, 每个请求 16 个 token, 模拟 step=3ms\n")
    print(f"  {'B':>3} | {'总耗时':>9} | {'吞吐 tok/s':>10} | {'平均TTFT':>9} | {'平均TPOT':>9}")
    print("  " + "-" * 56)
    for B in (1, 2, 4, 8, 16):
        elapsed, thr, ttft, tpot = asyncio.run(_bench_inner(B))
        print(f"  {B:>3} | {elapsed * 1000:7.1f}ms | {thr:10.0f} | "
              f"{ttft * 1000:7.1f}ms | {tpot * 1000:7.1f}ms")
    print("\n  -> 读法: B 超过 max_batch 后吞吐封顶, 而 TTFT 随排队线性上涨。")
    print("     这条此消彼长的曲线, 就是 P1 benchmark 要产出的东西。")
    print("     把 _client 里的 engine.submit 换成一次 HTTP POST + 读取 SSE 流, 就是真实压测。")


# ---------------------------------------------------------------- main

SECTIONS = {
    "gil": demo_gil,
    "pipeline": demo_pipeline,
    "asyncio": demo_asyncio,
    "futures": demo_futures,
    "bench": demo_bench,
}


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which != "all" and which not in SECTIONS:
        print(f"未知小节: {which}\n可选: all / {' / '.join(SECTIONS)}")
        sys.exit(1)
    names = list(SECTIONS) if which == "all" else [which]
    for name in names:
        SECTIONS[name]()


if __name__ == "__main__":
    main()
