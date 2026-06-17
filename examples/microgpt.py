"""
순수 파이썬만으로 GPT를 학습하고 추론하는 가장 작은 예제.
이 파일 하나가 전체 알고리즘입니다.
나머지는 전부 속도와 편의의 문제입니다.

한글 이름 생성용으로 각색한 microGPT.
"""

import math
import os
import random
from pathlib import Path

random.seed(42)


# 데이터셋: 한 줄에 하나씩 적힌 짧은 한글 문서(여기서는 이름)
# data/input.txt가 없으면 기본 한글 이름 목록을 만들어 바로 실행되게 합니다.
DEFAULT_DOCS = """
가람
가온
가은
건우
겨울
경민
규리
규빈
나래
나린
나윤
다빈
다온
도윤
도현
라온
민서
민재
민준
민지
바다
보라
서아
서연
서윤
서준
서진
서현
선우
소민
소율
수빈
수아
수연
수현
시온
시우
시윤
시현
아라
아린
아윤
예린
예준
예진
예찬
우빈
우주
유나
유빈
유진
윤서
윤아
윤재
윤지
은별
은서
은우
은지
이든
이안
재민
재윤
재현
정민
정우
주아
주원
주하
준서
준영
준우
지민
지아
지안
지우
지율
지윤
지호
지훈
채린
채원
채윤
태민
태오
태윤
태현
하늘
하린
하윤
하준
하진
한결
현서
현우
현준
혜린
혜원
희서
희원
""".strip()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = Path(os.getenv("MICROGPT_INPUT", PROJECT_ROOT / "data" / "input.txt"))

if not INPUT_PATH.exists():
    INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INPUT_PATH.open("w", encoding="utf-8") as f:
        f.write(DEFAULT_DOCS + "\n")

with INPUT_PATH.open(encoding="utf-8") as f:
    docs = [line.strip() for line in f if line.strip()]

random.shuffle(docs)
print(f"문서 수: {len(docs)}")


# 토크나이저: 문자열을 정수 토큰열로 바꾸고, 다시 문자로 되돌립니다.
# 한글 음절 하나가 문자 단위 토큰 하나가 됩니다.
uchars = sorted(set("".join(docs)))
stoi = {ch: i for i, ch in enumerate(uchars)}
BOS = len(uchars)  # 문장의 시작과 끝을 표시하는 특별 토큰
vocab_size = len(uchars) + 1
print(f"어휘 크기: {vocab_size}")


# Autograd: 계산 그래프에 체인룰을 재귀적으로 적용합니다.
class Value:
    __slots__ = ("data", "grad", "_children", "_local_grads")

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data ** (other - 1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        exp_data = math.exp(self.data)
        return Value(exp_data, (self,), (exp_data,))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# 모델 파라미터: 모델이 학습할 지식의 저장소입니다.
n_layer = 1
n_embd = 16
block_size = 8
n_head = 4
head_dim = n_embd // n_head


def matrix(nout, nin, std=0.08):
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


state_dict = {
    "wte": matrix(vocab_size, n_embd),
    "wpe": matrix(block_size, n_embd),
    "lm_head": matrix(vocab_size, n_embd),
}

for i in range(n_layer):
    state_dict[f"layer{i}.attn_wq"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wk"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wv"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wo"] = matrix(n_embd, n_embd)
    state_dict[f"layer{i}.mlp_fc1"] = matrix(4 * n_embd, n_embd)
    state_dict[f"layer{i}.mlp_fc2"] = matrix(n_embd, 4 * n_embd)

params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"파라미터 수: {len(params)}")


# 모델 구조: 토큰과 파라미터를 받아 다음 글자 확률의 재료인 logits를 만듭니다.
# GPT-2의 형태를 따르되, layernorm 대신 rmsnorm, GeLU 대신 ReLU, bias 없음으로 단순화합니다.
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def gpt(token_id, pos_id, keys, values):
    tok_emb = state_dict["wte"][token_id]
    pos_emb = state_dict["wpe"][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        # 1) 멀티 헤드 어텐션 블록
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f"layer{li}.attn_wq"])
        k = linear(x, state_dict[f"layer{li}.attn_wk"])
        v = linear(x, state_dict[f"layer{li}.attn_wv"])
        keys[li].append(k)
        values[li].append(v)

        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs : hs + head_dim]
            k_h = [ki[hs : hs + head_dim] for ki in keys[li]]
            v_h = [vi[hs : hs + head_dim] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)

        x = linear(x_attn, state_dict[f"layer{li}.attn_wo"])
        x = [a + b for a, b in zip(x, x_residual)]

        # 2) MLP 블록
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f"layer{li}.mlp_fc1"])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f"layer{li}.mlp_fc2"])
        x = [a + b for a, b in zip(x, x_residual)]

    logits = linear(x, state_dict["lm_head"])
    return logits


# Adam 옵티마이저와 그 상태 버퍼
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params)
v = [0.0] * len(params)


# 학습
num_steps = int(os.getenv("MICROGPT_STEPS", "800"))
for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [stoi[ch] for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)
        losses.append(-probs[target_id].log())

    loss = (1 / n) * sum(losses)
    loss.backward()

    lr_t = learning_rate * (1 - step / num_steps)
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad**2
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat**0.5 + eps_adam)
        p.grad = 0

    print(f"학습 {step + 1:4d} / {num_steps:4d} | 손실 {loss.data:.4f}", end="\r")


# 추론: 학습한 모델이 새 한글 이름을 지어냅니다.
temperature = float(os.getenv("MICROGPT_TEMPERATURE", "0.5"))
num_samples = int(os.getenv("MICROGPT_SAMPLES", "20"))

print("\n--- 추론: 새로 지어낸 한글 이름 ---")
for sample_idx in range(num_samples):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []

    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax([logit / temperature for logit in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])

    print(f"샘플 {sample_idx + 1:2d}: {''.join(sample)}")
