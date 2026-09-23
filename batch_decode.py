import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
MAX_GENERRATION=2**12
class BatchKVCache:
    def __init__(self,layer,batch,head_num,max_len,head_dim,dtype,device):
        self.k=torch.zeros(layer,batch,head_num,max_len,head_dim,dtype=dtype,device=device)
        self.v=torch.zeros_like(self.k)
        #PyTorch 用整数张量做 advanced indexing 时，要求索引是 torch.long
        self.write_pos=torch.zeros(batch,dtype=torch.long,device=device)
        self.max_len=max_len
        self.model_layer_num=layer
    def append_decode(self,new_k,new_v,b_idx,layer):
        #传进来的new_k必须是[batch,head_num,seq_len,head_dim]
        idx = b_idx.nonzero(as_tuple=True)[0]
        pos=self.write_pos[idx]
        #layer=torch.arange(new_k.shape[0],device=self.k.device)
        # L=layer[:,None].expand(new_k.shape[0], alive).reshape(-1)
        # #layer[:,None]:24行,1列,往列方向扩展,每一列都是相同的，拍扁后就是[0,1,2,3…………,23]*B
        # B=b_idx[None,:].expand(new_k.shape[0], alive).reshape(-1)
        # #b_idx[None,:]:1行，Batch列,往行方向扩展，每一行都是相同的，拍扁后就是[0*24],[1*24]…………[B*24]
        # P=pos[None,:].expand(new_k.shape[0], alive).reshape(-1)
        assert (self.write_pos + 1 <= self.max_len).all(), "超出预分配上限"
        #出现在下标里的多个张量索引（b_idx 和 self.pos）会按元素两两配对(0,0)(1,1)
        self.k[layer,idx,:,pos,:]=new_k[idx,:,0,:]
        self.v[layer,idx,:,pos,:]=new_v[idx,:,0,:]
    def append_prefill(self,k,v,lens):
        # k, v: [layer,B, H, L_padded, D],  lens: [B] (int tensor, 真实长度)
        layers,B, H, Lp, D = k.shape
        for layer in range(layers):
            K=k[layer,:,:,:,:]
            V=v[layer,:,:,:,:]
            total = int(lens.sum())
            #多个batch加起来的token数
            b_flat = torch.repeat_interleave(torch.arange(B, device=self.k.device), lens)
            #要扩展的张量如果是[0,1,2]，lens是[3,2,1]那就是按这个顺序进行扩展成[0,0,0,1,1,2]
            seq_pos = torch.arange(total, device=self.k.device) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
            #cumsum求累计求和参数决定哪一维，lens是[3,2,1]那结果就是[3,3+2,5+1]，这个结果减去lens就是个batch的token的起点为[0,3,5]
            #然后依旧是扩展lens成[0,0,0,3,3,5]
            #seq_pos是每个token在自己batch里的相对位置，[0,1,2,3,4,5]-[0,0,0,3,3,5]=[0,1,2,0,1,0]
            src_col = (Lp - lens)[b_flat] + seq_pos
            #若Lp=3，(Lp-lens)[b_flat]=[0,0,0,1,1,2],src_col=[0,1,2,1,2,2]
            self.k[layer,b_flat, :, seq_pos, :] = K[b_flat, :, src_col, :]
            self.v[layer,b_flat, :, seq_pos, :] = V[b_flat, :, src_col, :]
        bat_idx=torch.arange(B, device=self.k.device)
        self.write_pos[bat_idx] += lens[bat_idx]
    def view(self,layer):
        return(
            self.k[layer,:,:,:self.write_pos.max().item()+1,:],
            self.v[layer,:,:,:self.write_pos.max().item()+1,:]
        )
    def get_pos(self):
        return self.write_pos
    def reset(self):
        self.write_pos.zero_()
class BatchDecodeModel:
    def __init__(self,MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct",DTYPE= torch.bfloat16,max_batch=4):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE, low_cpu_mem_usage=True)
        self.model.to(DEVICE)
        self.model.eval()
        self.model_layer_num=len(self.model.model.layers)
        self.dtype=DTYPE
        self.cfg=self.model.config
        self.head_num=self.cfg.num_attention_heads
        self.kvhead_num=self.cfg.num_key_value_heads
        self.head_dim=self.cfg.hidden_size//self.head_num#只支持输出输入维度一致的模型
    def __call__(self,prompt):
        #这几步可改为HF提供的tokenizer.apply_chat_template(batch_messages,tokenize=True,padding=True,return_tensors="pt",add_generation_prompt=True)
        messages=[self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)for m in prompt]#只渲染成文本
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(messages, return_tensors="pt", padding=True)
        prompt_ids=enc["input_ids"].to(DEVICE)
        self.kvcache=BatchKVCache(self.model_layer_num,prompt_ids.shape[0],self.kvhead_num,MAX_GENERRATION,self.head_dim,dtype=self.dtype,device=DEVICE)
        with torch.no_grad():outputs=self.Forward(prompt_ids,(enc["attention_mask"]==0).to(DEVICE))
        print("生成： ",self.tokenizer.decode(outputs, skip_special_tokens=True))
    def RoPE(self,q,k,pos,inv_freq):
        f = pos.float()[:,:,None]*inv_freq[None,None,:]#f:(batch,seq_len,head_dim//2)
        emb = torch.cat([f, f], -1)#emb:(batch,seq_len,head_dim)
        cos,sin=emb.cos()[:,None,:,:],emb.sin()[:,None,:,:]#cos:(batch,1,seq_len,head_dim)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)#将float32转换为bf16
        ret = lambda t:torch.cat([-t[...,self.head_dim//2:],t[...,:self.head_dim//2]],dim=-1)#将后半取负，前后调换
        return cos*q+sin*ret(q),cos*k+sin*ret(k)
    def sample_next(self,logits,temperature=0.8,top_k=30):
        logits=logits[:,-1,:]
        logits = logits.float() / temperature
        kth = logits.topk(min(top_k, logits.size(-1)),dim=-1).values[:,-1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        return torch.multinomial(logits.softmax(-1), 1)
    def Forward(self,prompt_ids,key_pad_masks):
        x=self.model.model.embed_tokens(prompt_ids)#x:(batch,seq_len,hidden_dim)
        new_k=torch.zeros(self.model_layer_num,prompt_ids.shape[0],self.kvhead_num,prompt_ids.shape[1],self.head_dim,device=DEVICE)
        new_v=torch.zeros_like(new_k)
        T=prompt_ids.shape[1]#seq_len
        B=prompt_ids.shape[0]#batch
        #prefill
        for i in range(self.model_layer_num):
            layer=self.model.model.layers[i]
            self_att=layer.self_attn
            mlp=layer.mlp
            rope = getattr(self.model.model, "rotary_emb", None) or self_att.rotary_emb
            inv_freq = rope.inv_freq.detach().float().to(DEVICE)#取消计算图
            #开始推理,用张量的向量化操作进行
            orig=layer.input_layernorm(x)#orig:(batch,seq_len,hidden_dim)
            q=(orig@self_att.q_proj.weight.T+ self_att.q_proj.bias).view(B,T,self.head_num,self.head_dim).transpose(1,2)#q:(batch,head_num,seq_len,head_dim)
            k=(orig@self_att.k_proj.weight.T+ self_att.k_proj.bias).view(B,T,self.kvhead_num,self.head_dim).transpose(1,2)#k:(batch,kvhead_num,seq_len,head_dim)
            v=(orig@self_att.v_proj.weight.T+ self_att.v_proj.bias).view(B,T,self.kvhead_num,self.head_dim).transpose(1,2)#self_att.v_proj.weight.T:(C, kvhead_num * head_dim)
            pos=((~key_pad_masks).cumsum(-1) - 1).clamp(min=0)#修正位置旋码
            q,k=self.RoPE(q,k,pos,inv_freq)#加旋码
            scores=(q@k.repeat_interleave(self.head_num//self.kvhead_num,1).transpose(-2,-1))*self.head_dim**-0.5#att:(barch,head_num,seq_len,seq_len)
            neg = torch.finfo(scores.dtype).min#该数据类型的最小值
            scores=scores.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool,device=DEVICE)),neg)#加因果屏蔽
            key_pad_mask=key_pad_masks[:,None,None,:]#将key_pad_masks从[B,T]扩展为[B,1,1,T],pytorch的广播机制会在下一步虚拟复制为[B,head_num,T,T]
            scores=scores.masked_fill(key_pad_mask,neg)#加pad屏蔽
            att=scores.softmax(-1) @ v.repeat_interleave(self.head_num//self.kvhead_num, 1)#归一化后算最后的注意力矩阵
            x=x+att.transpose(1, 2).reshape(B, T, -1) @ self_att.o_proj.weight.T#残差连接和多头合并
            h = layer.post_attention_layernorm(x) 
            x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))#FFN
            new_k[i,:,:,:,:]=k[:,:,:,:]
            new_v[i,:,:,:,:]=v[:,:,:,:]
        lens=(~key_pad_masks).sum(-1)
        self.kvcache.append_prefill(new_k.to(torch.bfloat16),new_v.to(self.dtype),lens)
        x=self.model.model.norm(x)#最后一次归一
        logits = x @ self.model.lm_head.weight.T
        generation = torch.full((B, MAX_GENERRATION+T),self.tokenizer.pad_token_id,dtype=torch.long,device=DEVICE)#generaion:[batch,MAX]
        generation_num=torch.zeros(B,dtype=int,device=DEVICE)#generation:[batch]
        #generation=torch.zeros(prompt_ids.shape[0],MAX_GENERRATION,device=DEVICE)
        generation[torch.arange(B),generation_num]=self.sample_next(logits).squeeze(-1)
        generation_num+=1
        eos_set = {self.tokenizer.eos_token_id}#分词器里的结束符
        g = self.model.generation_config.eos_token_id#模型里的结束符
        if g is not None:eos_set |= set(g) if isinstance(g, (list, tuple)) else {g}#合并
        eos_tensor = torch.tensor(list(eos_set), dtype=torch.long, device=DEVICE)
        alive=torch.full((B,),True,dtype=torch.bool,device=DEVICE)
        #decode
        rope = getattr(self.model.model, "rotary_emb", None)# or self_att.rotary_emb
        inv_freq = rope.inv_freq.detach().float().to(DEVICE)
        for step in range(240):
            alive=alive.masked_fill(torch.isin(generation[torch.arange(B,device=DEVICE),generation_num-1], eos_tensor),False)
            if (~alive).all():break
            x=self.model.model.embed_tokens(generation[torch.arange(B,device=DEVICE),generation_num-1][:,None])#x_kv:(batch,1,hidden_dim)
            for i in range(self.model_layer_num):
                layer=self.model.model.layers[i]
                self_att=layer.self_attn
                mlp=layer.mlp
                #开始推理
                orig=layer.input_layernorm(x)#orig:(batch,1,hidden_dim)
                q=(orig@self_att.q_proj.weight.T+ self_att.q_proj.bias).view(B,1,self.head_num,self.head_dim).transpose(1,2)#q:(batch,head_num,1,head_dim)
                k=(orig@self_att.k_proj.weight.T+ self_att.k_proj.bias).view(B,1,self.kvhead_num,self.head_dim).transpose(1,2)#k:(batch,kvhead_num,1,head_dim)
                v=(orig@self_att.v_proj.weight.T+ self_att.v_proj.bias).view(B,1,self.kvhead_num,self.head_dim).transpose(1,2)#self_att.v_proj.weight.T:(C, kvhead_num * head_dim)
                q,k=self.RoPE(q,k,self.kvcache.write_pos[:,None],inv_freq)
                self.kvcache.append_decode(k,v,alive,i)
                k,v=self.kvcache.view(i)#k:(batch,kvhead_num,MAX,head_dim),满宽
                scores=(q@k.repeat_interleave(self.head_num//self.kvhead_num,1).transpose(-2,-1))*self.head_dim**-0.5#att:(barch,head_num,1,MAX)
                valid = torch.arange(int((self.kvcache.write_pos.max()+1).item()),device=DEVICE)[None, :] <( self.kvcache.write_pos+1)[:, None]# [B, L] ← 这一行
                scores = scores.masked_fill(~valid[:, None, None], torch.finfo(scores.dtype).min)#[B,1,1,MAX] 再广播一次，对齐到[B,H,1,MAX]
                att=scores.softmax(-1) @ v.repeat_interleave(self.head_num//self.kvhead_num, 1)#att:[B,H,1,hidden_dim]
                x=x+att.transpose(1, 2).reshape(B, 1, -1) @ self_att.o_proj.weight.T
                h = layer.post_attention_layernorm(x)
                x = x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))#FFN
            self.kvcache.write_pos+=alive.long();
            x=self.model.model.norm(x)
            logits = x @ self.model.lm_head.weight.T
            logits[~alive] = float('-inf')# 已完成者整行灌-inf
            logits[~alive,:,self.tokenizer.pad_token_id] = 0.0# 再给pad开个口子
            generation[torch.arange(B,device=DEVICE),generation_num]=self.sample_next(logits).squeeze(-1)
            generation_num[alive]+=1
        return generation