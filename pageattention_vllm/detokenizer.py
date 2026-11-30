import codecs


def build_byte_decoder() -> dict[str, int]:
    """构造 ByteLevel BPE 的 字符 → 原始字节 逆映射。

    适用于 Qwen2/Qwen3、GPT-2 风格的 ByteLevel BPE。
    不直接依赖 Transformers 的内部函数，避免版本变动导致导入失败。
    """
    #可打印、可见、不被系统特殊处理”的字符集合
    bs = (
        list(range(ord("!"), ord("~") + 1))#!"#$%&'()*+,-./0-9:;<=>?@A-Z[\]^_a-z{	}~` |
        + list(range(ord("¡"), ord("¬") + 1))#¡¢£¤¥¦§¨©ª«¬
        + list(range(ord("®"), ord("ÿ") + 1))#®¯°±²³´µ¶·¸¹º»¼½¾¿À-ÖØ-öø-ÿ
    )
    cs = bs[:]
    n = 0

    for b in range(256):
        if b not in bs:
            bs.append(b)#原特殊字符的原字节，如0
            cs.append(256 + n)#特殊字节的代位码，如256
            n += 1

    #前面构造好的 (bs, cs) 配对，反向组成一个 “安全字符 → 字节值” 的字典
    #{'!': 33, '"': 34, ..., 'ÿ': 255, 'Ā': 0, 'ā': 1, ..., 'Ņ': 173}
    return {chr(c)
            : b for b, c in zip(bs, cs)}



# 所有请求共用只读映射，不需要每个请求重新构建
BYTE_DECODER = build_byte_decoder()


class IncrementalDetokenizer:
    """Qwen ByteLevel BPE 的增量解码器。

    每个生成请求必须创建独立实例，因为 UTF-8 decoder 内部保存着
    该请求尚未完成的字符字节。
    """

    def __init__(self, tokenizer, skip_special_tokens=True):
        self.tokenizer = tokenizer
        self.skip_special_ids = (
            #创建后不能修改的set
            frozenset(tokenizer.all_special_ids)
            if skip_special_tokens
            else frozenset()
        )

        #增量解码器（IncrementalDecoder）内置缓冲区状态机
        #会将末尾未完成的字节暂存在内部缓冲区
        # errors="replace" 只影响最终仍无法组成合法 UTF-8 的字节；
        # 正常的、暂时不完整的字节会在内部等待，不会立刻产生 U+FFFD。
        self.utf8_decoder = codecs.getincrementaldecoder("utf-8")(
            errors="replace"
        )
        self.flushed = False

    def push(self, token_id: int) -> str:
        """加入一个 token，返回本次可以安全发送的文本。

        返回值可能为空字符串，例如只收到了 emoji 的部分字节。
        """
        if self.flushed:
            raise RuntimeError("cannot push token after flush()")

        if token_id in self.skip_special_ids:
            return ""

        token = self.tokenizer.convert_ids_to_tokens(token_id)#id->具体的token字符串
        if token is None:
            raise ValueError(f"unknown token id: {token_id}")

        try:
            data = bytes(BYTE_DECODER[char] for char in token)


        except KeyError as exc:
            raise ValueError(
                f"token {token!r} is not compatible with ByteLevel decoding"
            ) from exc

        # final=False：不完整的 UTF-8 后缀保存在 decoder 内部
        #这一步可以直接用UTF-8编码来生成中文
        return self.utf8_decoder.decode(data, final=False)

    def extend(self, token_ids) -> str:
        """一次加入多个 token，返回拼接后的可发送文本。"""
        return "".join(self.push(token_id) for token_id in token_ids)

    def flush(self) -> str:
        """生成结束，输出最后剩余的文本。

        如果结束时仍有不完整的 UTF-8 字节，此时才用 U+FFFD 表示。
        重复调用不会重复输出。
        """
        if self.flushed:
            return ""

        self.flushed = True
        return self.utf8_decoder.decode(b"", final=True)#清理缓存区