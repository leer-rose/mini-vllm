# manual_infer.py —— 拆开 generate()：权重进显存 + 手写推理循环 + 肉眼看 KV cache
# 安装: pip install torch transformers>=4.43 accelerate
# 硬件: 约 2GB 显存即可；无 GPU 也能跑（CPU 慢些，机制完全一样）

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from batch_decode import BatchDecodeModel
#from transformers import StaticCache
#前者是模型本身，后者是分词器

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # 24层, hidden=896, 14查询头/GQA 2个KV头
DTYPE    = torch.bfloat16
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
LINE     = "-" * 74
torch.manual_seed(0)
# def vram(tag):
#     """torch 显存账本: allocated=张量真占用, reserved=向驱动整块申请的(含碎片)"""
#     if DEVICE == "cuda":
#         #torch.cuda.memory_allocated()这个fuc用来获取实际存活的张量占用的显存
#         #torch.cuda.memory_reserved()是从驱动的角度来判断分配了多少显存给程序
#         print(f"  显存[{tag:<10}] allocated={torch.cuda.memory_allocated()/2**20:8.1f} MiB"
#               f"   reserved={torch.cuda.memory_reserved()/2**20:8.1f} MiB")

# def cache_layers(pkv):
#     """把不同版本 transformers 的 past_key_values 统一成 [(K层0, V层0), ...]"""
#     #这个版本的cache是分开成两层来存的，k是一个列表，v是列表
#     if hasattr(pkv, "key_cache"):       # DynamicCache: 4.36 ~ 4.54
#         return list(zip(pkv.key_cache, pkv.value_cache))
#     #这个版本是用列表存的对象，对象里面包含了k和v
#     if hasattr(pkv, "layers"):          # 4.55+ 新版 Cache API
#         return [(l.keys, l.values) for l in pkv.layers]
#     #这个版本就是元组里存的kv对
#     return list(pkv)                    # 更老版本: ((k,v), (k,v), ...)

# def sample_next(logits, temperature=0.7, top_k=50):
#     """手写采样: 温度缩放 → top-k 截断 → softmax → 按概率抽 1 个"""
#     #logits现在是一个一维的值，和词表一样长，里面是每个词的得分
#     #将token转为float32位精度来进行计算，logits里是所有词表的得分，temperature用来调控词之间的差距
#     #temperature如果越小，则差距越大结果越趋近于确定每次都会只选得分最多的那个token
#     logits = logits.float() / temperature
#     #截断分数的前top_k个token，返回第50名的index
#     kth = logits.topk(min(top_k, logits.numel())).values[-1]
#     #把这个布尔数组，塞进 logits 的中括号里当索引时，PyTorch 会自动把 True 对应位置的真实数值挑出来。
#     #logits<kth返回的是一个布尔矩阵
#     logits[logits < kth] = float("-inf")
#     #这一步先进行e^分数这一步，然后转化为总和为1的概率，最后再根据概率抽取一个token
#     return int(torch.multinomial(logits.softmax(-1), 1))

# #load一个分词器
# tok = AutoTokenizer.from_pretrained(MODEL_ID)

# # ════ ① 权重怎么进显存: safetensors → CPU RAM(mmap) → 一次 H2D 拷贝 ════
# print(LINE, "\n① 权重加载")
# vram("加载前")
# #将模型加载进model变量，low_cpu_mem_usage是将磁盘的数据映射到内核的页缓存中
# #进程拿到的就是页缓存的物理地址，省去了拷贝到用户地址的内存占用
# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_ID, torch_dtype=DTYPE, low_cpu_mem_usage=True)  # 先落 CPU，low_cpu_mem 避免 RAM 翻倍
# #model.parameters()函数用来获取模型里的所有张量的生成器，next是只要第一个张量的生成器，device是获取张量所在的设备
# print(f"  权重所在设备: {next(model.parameters()).device}")
# vram("CPU加载后")
# model.to(DEVICE)                 # ★ "进显存"就是这一步：一次性 H2D 拷贝，此后权重常驻不动
# #这一步是放行所有神经元
# model.eval()
# print(f"  权重所在设备: {next(model.parameters()).device}")
# vram("搬进显存后")

# n_par = sum(p.numel() for p in model.parameters())
# #p.numel是获取张量的元素个数，p.element_size是获取元素的大小
# w_b   = sum(p.numel() * p.element_size() for p in model.parameters())
# print(f"  参数量 {n_par/1e6:.0f}M → bf16 下 {w_b/2**20:.0f} MiB（每参数 2 字节，没有任何魔法）")
# print("  最大的 5 个张量:")
# #model.name_parameters()返回的是名字加张量的一个二元组
# #key=lambda x: -x[1].numel()是排序规则，取元组中的第二个元素也就是张量的负数(倒排)进行排序
# #[:5]是用来取前五的
# for n, p in sorted(model.named_parameters(), key=lambda x: -x[1].numel())[:5]:
#     print(f"    {p.numel()*p.element_size()/2**20:7.1f} MiB  {n}")

# # ════ ② prefill: 整个 prompt 一次前向, 每层的 K/V 顺势存进 cache ════
# print(LINE, "\n② prefill（prompt 并行编码）")
# #messages = [
# #    {
# #        "role": "user",
# #        "content": "用一句话解释大模型推理里的 KV cache 是什么。"
# #    }
# #    这个{}里是一个字典有两个键值对
# #]
# #这是一个字典列表
# messages = [{"role": "user", "content": "你个乐子。"}]
# #这个函数是将message转换成标准的纯文本的数据格式
# #add_generation_prompt这个参数是将<|im_start|>assistant加到文本的最后引导模型进行回答的
# #return_tensors这个参数是将返回的普通列表转换为pytorch的张量tensor，因为分词器的返回结果只是普通的列表
# #return_dict这个参数用来返回值添加掩码，不然就只返回张量，掩码是用来标记张量中某一行里哪个位置是填充的无效的
# #enc拿到的就是经过引导分词并换成对应token张量的字典
# #{
# #    "input_ids": tensor([[151644, 8948, ...]]), 
# #    "attention_mask": tensor([[1, 1, 1, ...]])
# #}
# #这两个key的名字时固定的
# enc = tok.apply_chat_template(messages, add_generation_prompt=True,
#                               return_tensors="pt", return_dict=True)
# #将提示词载入gpu然后接受返回的gpu中的张量
# prompt_ids = enc["input_ids"].to(DEVICE)
# #prompt_ids是一个行数*最大token数的张量，shape[0]就是获取行数，shape[1]就是获取最大的token数
# print(f"  prompt: {prompt_ids.shape[1]} 个 token")
# #重置显存占用的峰值
# if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
# #torch.no_grad用来关闭中间用来进行反向传播的中间值
# #out用来接受model返回的推理结果，use_cache用来开启kv cache，out里就会包含历史kv cache
# #with是一种实现RALL的关键字，进入with块时调用类的__enter__，出去with块时调用__exit__
# with torch.no_grad():
#     out = model(prompt_ids, use_cache=True)      # ← 整个 prompt 只跑一次, T 个位置并行
# #kv cache，但是这个时候里面还是包含了kv cache的对象
# past   = out.past_key_values
# #将kv cache从对象中提取出来
# layers = cache_layers(past)
# K0, V0 = layers[0]
# #shape里对应的分别是句子数，kv头数，token数，头维度
# print(f"  第 0 层  K: {tuple(K0.shape)}  V: {tuple(V0.shape)}  dtype={K0.dtype}")
# print(f"  维度 = (batch, kv_heads, 已缓存token数, head_dim)，共 {len(layers)} 层，每层一对")
# #读取配置文件，config里有模型的向量维度以及kv头数量
# cfg      = model.config
# kv_bytes = sum(k.nbytes + v.nbytes for k, v in layers)
# per_tok  = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads
#             * (cfg.hidden_size // cfg.num_attention_heads) * DTYPE.itemsize)
# #公式：k和v占显存一样，所以乘2
# #有24层transformer，每层都有kv矩阵，所以乘24
# #本来应该是乘以总头数14的，因为一个token的总维度就是用头数乘以头维度，一个头维度是64，14个64维才能
# #拼成896维，所以要存14个1*64矩阵，但是这个模型只用了2个kv头去匹配14个q头，所以有7个q头公用一个kv矩阵
# #只用存2个kv矩阵就可以拼出896维了，因为最后拼回来的时候有7个1*64矩阵长得一摸一样
# #每次参数都是bp16精度的，占两个字节
# print(f"  当前 cache {kv_bytes/2**20:.2f} MiB；公式: 2(K,V)×{cfg.num_hidden_layers}层×"
#       f"{cfg.num_key_value_heads}kv头×{cfg.hidden_size//cfg.num_attention_heads}维×2字节 = {per_tok} B/token")
# print(f"  查询头 {cfg.num_attention_heads} 个 vs KV头 {cfg.num_key_value_heads} 个 → GQA 让 cache 省 "
#       f"{cfg.num_attention_heads // cfg.num_key_value_heads} 倍")
# if DEVICE == "cuda":
#     print(f"  prefill 峰值显存 {torch.cuda.max_memory_allocated()/2**20:.0f} MiB（权重+激活，激活随 prompt 变长）")

# # ════ ③ 手写 decode 循环: 每步只喂 1 个 token, 读 cache + 追加 1 条 K/V ════
# print(LINE, "\n③ decode（手写循环，逐 token 生成）")
# #这是一个结束符的集合，为的是用in来查找生成了结束符没有，这个集合是来自分词器的
# eos_set = {tok.eos_token_id}
# #这个也是结束符的列表，来自模型生成配置器
# g = model.generation_config.eos_token_id
# #|=是集合原地合并的意思，如果g是单元素就直接set(g)，如果是list或者tuple，就转换为集合
# if g is not None:
#     eos_set |= set(g) if isinstance(g, (list, tuple)) else {g}
# #用sample_next函数根据logits里的得分预测下一个token的id是什么
# next_tok = sample_next(out.logits[0, -1])        # prefill 最后一个位置 → 第 1 个新 token
# #gen里记录的是新生成的token，每多一个token就会append()进去，然后直接decode(gen)得到输出
# #k_prev里面记录的是kv cache了多少token
# gen, k_prev = [], K0.shape[2]
# #记录现在的kv cache的状态
# snap = K0.clone()                                # 快照，等下做冻结证明
# if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()

# for step in range(240):
#     gen.append(next_tok)
#     t0 = time.perf_counter()
#     with torch.no_grad():
#         #第一个参数传进去了最新一个token的id，第二个参数是指将这个张量生成在DEVICE里
#         #因为最开始prefill的时候分词器生成的是张量是默认在cpu中，这里是为了直接将张量生成在gpu中
#         out = model(torch.tensor([[next_tok]], device=DEVICE),   # ★ 输入只有这 1 个 token
#                     past_key_values=past, use_cache=True)
#     past = out.past_key_values
#     next_tok = sample_next(out.logits[0, -1])
#     dt = (time.perf_counter() - t0) * 1000
#     if step < 4 or step % 8 == 0:
#         cur = sum(k.nbytes + v.nbytes for k, v in cache_layers(past))
#         print(f"  step {step:2d}: +1 token, 第0层K {tuple(cache_layers(past)[0][0].shape)},"
#               f" cache {cur/2**20:.2f} MiB, {dt:6.1f} ms/步")
#     if next_tok in eos_set: break

# print("  生成:", tok.decode(gen, skip_special_tokens=True))
# print(f"  ✓ 冻结证明: 前 {k_prev} 个 token 的 K/V 逐位不变 = "
#       f"{torch.equal(cache_layers(past)[0][0][:, :, :k_prev], snap)}（cache 只追加，不重算）")
# if DEVICE == "cuda":
#     print(f"  decode 新增峰值 ≈ {torch.cuda.max_memory_allocated()/2**20 - w_b/2**20:.1f} MiB"
#           f" —— 权重不动，新增≈KV cache")

# # ════ ④ 对照实验: 没有 cache 会怎样 —— 每步重算整个前缀 ════
# print(LINE, "\n④ 对照：无 cache（每步重算全部前缀，贪心解码；CPU 慢可把 n_steps 改小）")
# def greedy(use_cache, n_steps=16):
#     ids, past, times = prompt_ids.clone(), None, []
#     for t in range(n_steps):
#         t0 = time.perf_counter()
#         with torch.no_grad():
#             #用整数（如 -1）会消掉那一层维度，用冒号（如 -1:）则能保留那一层维度，:就是这个维度的全都要
#             #x:就是从这个维度的多少开始都要，如果没有:的话就会降维
#             o = model(ids if (not use_cache or t == 0) else ids[:, -1:],
#                       past_key_values=past, use_cache=use_cache)
#         past = o.past_key_values if use_cache else None
#         #0.logits[0,-1]是取出最后一个词的预测分数，armax是直接取分数最大的那个，返回的是一个id一个标量
#         #.view(1,1)是将标量转换为二维的张量，(1，1)里存的就是那个id
#         #cat([要拼接的参数]，拼接第几维)
#         ids  = torch.cat([ids, o.logits[0, -1].argmax().view(1, 1)], dim=1)
#         times.append((time.perf_counter() - t0) * 1000)
#     return ids, times

# ids_c, t_c = greedy(True)
# ids_n, t_n = greedy(False)
# print(f"  两条路径 token 完全一致: {torch.equal(ids_c, ids_n)}（省的只是算力，不是效果）")
# print(f"  有cache: {t_c[0]:.1f} → {t_c[-1]:.1f} ms/步（持平，每步只算 1 个新位置）")
# print(f"  无cache: {t_n[0]:.1f} → {t_n[-1]:.1f} ms/步（随变长线性涨，每步重算 {ids_n.shape[1]} 个位置）")

# # ════ ⑤ 进阶: 手写第 0 层(RoPE+GQA+SwiGLU), 和模型内部逐位对账 ════
# print(LINE, "\n⑤ 手写第 0 层 attention，与模型内部对账（跑不通可跳过，不影响前面结论）")
# #第0层transformer的全部东西，自注意力模块，前馈神经模块
# L0, sa, mlp = model.model.layers[0], model.model.layers[0].self_attn, model.model.layers[0].mlp
# #注意力头的数量就是输入会被分成几份的数量，kv头的数量
# n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
# #q_proj的权重中第1维是输出的隐藏维度，第2维是输入的隐藏维度
# hd = sa.q_proj.weight.shape[0] // n_h            # 64
# #getattr函数是动态获取对象属性的函数，第一个参数是对象，第二个参数是要获取的属性，第三个参数是没找到不报错而是返回None
# #or就是或，前面的值为真就不执行后面的代码，若为none就执行
# #sa.rotary_emb是到第0层的transformer层里找RoPE模块
# rot = getattr(model.model, "rotary_emb", None) or sa.rotary_emb
# #这一步是将PoRE模块的频率表取出来，现在的模型的头的维度是64，那么64就会被切成32对二维向量，从1到32编号
# #每一个二维向量编号对应的频率是freqs = 1.0 / (base ** (torch.arange(0, dim, 2) / dim)) 
# #i越大频率越小，而inv_freq里就是从1到32的频率表
# #用位置m*inv_freq得到的就是旋转角度用于得到正余弦
# #detach函数用于将inv_freq和RoPE模块剥离，不会建立用于反向传播的计算图，但还是会共享内存
# #因为pytorch的赋值是引用传递而不是值拷贝
# inv_freq = rot.inv_freq.detach().float().to(DEVICE)      # [hd/2] = [32]
# def rope(q, k, pos):
#     #outer函数是将两个变量做笛卡尔积，pos就是token的序列号列表，最后f就是一个二维张量，第1维就是token数量，第2维就是对应位置token的第i个旋转角度
#     f   = torch.outer(pos.float(), inv_freq)
#     #将两个张量拼起来，因为一个张量的第2维只有头维度的一般，要将头维度全部旋转就要将张量扩展为原来的两倍
#     emb = torch.cat([f, f], -1)
#     #emb.cos() → 形状 (seq_len, head_dim)，比如 (6, 128)
#     #None的作用是在指定位置插入一个大小为 1 的新维度。连续写两个 [None, None]，就是在最前面插两个维度
#     #因为 Query 和 Key 的形状是 4 维的：q 的形状: (batch_size, num_heads, seq_len, head_dim)
#     cos, sin = emb.cos()[None, None], emb.sin()[None, None]
#     #此时的cos里的元素类型是float32，但是权重矩阵的元素类型大概率是fp16或者bf16，这一步是转为与矩阵元素类型相同
#     cos, sin = cos.to(q.dtype), sin.to(q.dtype) 
#     #这里的r作用就是后半取负，然后前后半交换
#     #这么做的原因就是RoPE的实现是x0与x32配对，这么做在结果上等价于将(x0,x32)和旋转矩阵相乘
#     r = lambda t: torch.cat([-t[..., hd//2:], t[..., :hd//2]], -1)   # rotate_half
#     return q*cos + r(q)*sin, k*cos + r(k)*sin

# with torch.no_grad():
#     # --- prefill 时的第 0 层 ---
#     x = model.model.embed_tokens(prompt_ids)     # 第 0 层的输入 = 词嵌入
#     #x.shape=(Batch_Size,Seq_Len,Hidden_Dim)，这一步拿到的是这句话的token数
#     T = x.shape[1]
#     h = L0.input_layernorm(x)
#     #矩阵乘法规则 输入 @ 权重转置 = 输出，这里取了转置 .T
#     #权重的形状是 (输出维度, 输入维度)，到了完整的 Query 向量，形状变为 (1, T, hidden_dim)
#     #这一步用 .view() 改变了张量的形状，形状变成了 (1, T, 头数, 头维度)
#     #transpose将形状最终变成了(Batch, num_heads, SeqLen, head_dim)
#     #@是pytorch定义的矩阵乘法
#     q = (h @ sa.q_proj.weight.T).view(1, T, n_h,  hd).transpose(1, 2)
#     k = (h @ sa.k_proj.weight.T).view(1, T, n_kv, hd).transpose(1, 2)
#     v = (h @ sa.v_proj.weight.T).view(1, T, n_kv, hd).transpose(1, 2)
#     #device=x.device是为了让这个参数在gpu中创建而不是cpu中
#     q, k = rope(q, k, torch.arange(T, device=x.device))
#     #n_h // n_kv 就是复制倍数，repeat_interleave(..., 1) 表示沿着第 1 维（头数维度）进行重复。这样 K 的头数就和 Q 完全一样了。
#     #transpose(-2, -1)：转置 K 矩阵
#     #hd**-0.5：缩放，因为 Q 和 K 做点积时，数值会随着维度变大而越来越大
#     att = (q @ k.repeat_interleave(n_h//n_kv, 1).transpose(-2, -1)) * hd**-0.5
#     #torch.ones(T, T, dtype=torch.bool, ...)：造一个全 True 的T*T方阵
#     #torch.tril(...)：取下三角，就是把上三角全部变为false
#     #~：按位取反，被掩码盖住不该看的位置的bool值就是Ture，能看的就是false
#     #masked_fill(mask, float("-inf"))：将为Ture填充负无穷
#     att = att.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool,
#                             device=att.device)), float("-inf"))     # causal 掩码
#     #att.softmax(-1)：Softmax 归一化，把分数变成 0 到 1 之间的概率权重，且每一行加起来等于 1
#     #v.repeat_interleave(n_h//n_kv, 1)：对 V 进行 GQA 扩展
#     #结果 o 的形状变成了 (1, n_h, T, hd)
#     o = att.softmax(-1) @ v.repeat_interleave(n_h//n_kv, 1)
#     #.reshape(1, T, -1)：把后面的 n_h 和 hd 两个维度展平拼接在一起，形状变成 (1, T, hidden_dim)
#     #@ sa.o_proj.weight.T：将多个头的信息拼接回一起
#     #x = x + ...：残差连接
#     x = x + o.transpose(1, 2).reshape(1, T, -1) @ sa.o_proj.weight.T
#     #升维与分流：mlp.gate_proj(x) 和 mlp.up_proj(x)
#     #激活函数：mlp.act_fn(...)
#     #门控相乘：act_fn(...) * mlp.up_proj(x)
#     #降维：mlp.down_proj(...)
#     #残差连接：x = x + ...
#     x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))      # SwiGLU
#     #model(prompt_ids, ...)：模型前向传播
#     #output_hidden_states=True：要求返回所有层的隐藏状态
#     #.hidden_states[1]：取出第 1 层的输出
#     #这一行是调用标准前向，用来做对比
#     ref = model(prompt_ids, output_hidden_states=True).hidden_states[1]
#     print(f"  prefill: 手写 vs 内部 最大偏差 {(x-ref).abs().max().item():.2e}（bf16 下 <1e-2 即一致）")

#     # --- decode 时的第 0 层: 只算 1 个新 token，K/V 追加进 cache ---
#     #ids_c 是上一步argmax选出的 token 序列，形状是 (1, T)，ids_c[0, -1] 取出序列里的最后一个就是刚刚预测出来的那个新词
#     #.item() 把它从张量变成普通的 Python 数字，torch.tensor([[...]]) 再把它包装成一个形状为 (1, 1) 的张量
#     o2 = model(torch.tensor([[ids_c[0, -1].item()]], device=DEVICE),
#                past_key_values=past, use_cache=True, output_hidden_states=True)
#     #o2.past_values if hasattr(o2, "past_values") else o2.past_key_values：兼容性处理
#     Kc, Vc = cache_layers(o2.past_values if hasattr(o2, "past_values") else o2.past_key_values)[0]
#     #这个隐藏状态是进入每层transformer层的上一层的输出矩阵
#     xe = o2.hidden_states[0]                     # 新 token 的词嵌入 [1,1,896]
#     #层归一化
#     h  = L0.input_layernorm(xe)
#     #transpose将形状最终变成了(Batch, num_heads, SeqLen, head_dim)
#     q  = (h @ sa.q_proj.weight.T).view(1, 1, n_h,  hd).transpose(1, 2)
#     k  = (h @ sa.k_proj.weight.T).view(1, 1, n_kv, hd).transpose(1, 2)
#     v  = (h @ sa.v_proj.weight.T).view(1, 1, n_kv, hd).transpose(1, 2)
#     #将q，k加旋码
#     q, k = rope(q, k, torch.tensor([Kc.shape[2] - 1], device=xe.device))  # 位置 = 已缓存长度
#     #去掉HF算的最后一个cache，将最后一个换成刚刚手算的kv
#     k = torch.cat([Kc[:, :, :-1], k], dim=2)     # ★ 去掉 HF 刚追加的那条，换成我自己算的
#     v = torch.cat([Vc[:, :, :-1], v], dim=2)     #   （单 query 看到所有前缀，无需掩码）
#     #做q@k的注意力计算
#     att = (q @ k.repeat_interleave(n_h//n_kv, 1).transpose(-2, -1)) * hd**-0.5
#     #做注意力@V的得分计算
#     #结果 o 的形状变成了 (1, n_h, T, hd)
#     o = att.softmax(-1) @ v.repeat_interleave(n_h//n_kv, 1)
#     #拼接和进行残差连接
#     x2 = xe + o.transpose(1, 2).reshape(1, 1, -1) @ sa.o_proj.weight.T
#     #门控+升维+降维+残差连接
#     x2 = x2 + mlp.down_proj(mlp.act_fn(mlp.gate_proj(x2)) * mlp.up_proj(x2))
#     print(f"  decode : 手写 vs 内部 最大偏差 {(x2-o2.hidden_states[1]).abs().max().item():.2e}")

# print(LINE)
# print(f"显存总账 = 权重(常驻 {w_b/2**20:.0f} MiB) + KV cache({per_tok} B/token，32k 上下文≈"
#       f"{per_tok*32768/2**20:.0f} MiB) + 激活(峰值)")
print(LINE, "\n手写多batch推理：")
batch_model=BatchDecodeModel()
messages=[[{"role":"user","content":"你个乐子"}],
          [{"role":"system","content":"你是deepseek，一个永远不会出错的天才助手"},
           {"role":"user","content":"你是什么模型"}],
        ]
batch_model(messages)