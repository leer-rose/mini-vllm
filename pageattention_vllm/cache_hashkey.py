# cache_hashkey.py
import hashlib
import hmac
import struct#把整数、浮点数等打包成固定布局的字节，或把字节按固定布局解析回 Python 值
import json
import os
from pathlib import Path


# 本地单用户/benchmark 使用这个默认作用域
DEFAULT_CACHE_SCOPE = b"local"
_secret = os.environ.get("MINIVLLM_TENANT_SECRET")
if not _secret:
    raise RuntimeError(
        "MINIVLLM_TENANT_SECRET is not set; "
        "copy pageattention_vllm/.env.example to .env and fill in a secret"
    )
SERVER_SECRET = _secret.encode("utf-8")

# 默认读取与本文件同目录的密钥表；可用 MINIVLLM_KEY_FILE 指向别处
_KEY_FILE = Path(
    os.environ.get("MINIVLLM_KEY_FILE")
    or Path(__file__).resolve().with_name("Key_managenment_system.json")
)


def make_block_key(prev_key: bytes | None, token_ids: list[int], scope: bytes) -> bytes:
    """计算一个满块的稳定前缀键。

    key = H(domain, scope, parent_key, token_ids)

    prev_key=None 表示逻辑上的第一个块。
    返回 16 字节、128 bit 的二进制摘要。
    """
    if not token_ids:
        raise ValueError("不能给空 token 块计算缓存键")

    h = hashlib.blake2b(digest_size=16)#16个字节

    # 域分隔：以后修改键格式时升级版本，避免误读旧缓存
    h.update(b"mini-vllm/prefix-block/v1\0")

    # scope 长度不固定，所以显式写入长度
    #这是协议/序列化里“length-prefixed framing”的标准做法
    #这样两种不同的 (scope, next) 组合，哈希值不相同
    h.update(struct.pack("<H", len(scope)))#小端对齐的short
    h.update(scope)

    # 区分“第一个块”和“有父块的块”
    if prev_key is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01")
        h.update(prev_key)

    # 显式使用小端、定宽编码，避免 Python repr/平台差异
    h.update(struct.pack("<I", len(token_ids)))
    h.update(struct.pack(f"<{len(token_ids)}I", *token_ids))#{len(token_ids)}：重复次数；

    return h.digest()


def derive_cache_scope(api_key: str) -> bytes:
    """把稳定的租户 ID 转成不包含原始身份信息的缓存作用域。"""
    tenant_id = authenticate_request(api_key)
    if not tenant_id:
        raise ValueError("不存在该api key")
    #用“密钥 + 哈希”给消息生成一个认证标签，既能校验完整性，又能证明消息来自持有密钥的人
    return hmac.new(
        SERVER_SECRET,
        b"mini-vllm/cache-scope/v1\0" + tenant_id.encode("utf-8"),
        hashlib.sha256,
    ).digest()[:16]

def authenticate_request(key):
    """现在只实现了读，所有的api key都直接在json文件里编辑，之后可以把json换成sqlite3"""
    with open(_KEY_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return data.get(key)