from engine import MiniConfig, MiniVLLM
from session import Session
# 思考模式开着时，思考块也算输出 token，max_new_tokens 要给够，否则会卡在半截思考上
cfg = MiniConfig(max_new_tokens=2048)
eng = MiniVLLM(cfg)

def turn(sess, text):
    sess.add_request(text)
    eng.run_until_done()
    answer = sess.get_answer()          # 先取回答，它会把 last_reasoning 一起填好
    if sess.last_reasoning:
        print(f"[思考]\n{sess.last_reasoning}\n")
    print(f"[回答]\n{answer or '(空 —— 多半是 max_new_tokens/context 用完了)'}\n")

prompt = input("ask:")
s1 = Session(eng)
turn(s1, prompt)
prompt = input("ask more: ")
turn(s1, prompt)
