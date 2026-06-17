"""
순수 파이썬만으로 BPE/서브워드 토크나이징과 GPT 학습을 함께 보는 예제.
이 파일 하나가 전체 알고리즘입니다.

한글 음절 문자에서 시작해 자주 붙는 token pair를 병합하고,
반복 표현이 있는 짧은 한국어 문장 데이터로 작은 GPT를 학습합니다.
"""

import argparse
import math
import os
import random


DEFAULT_DOCS = """
토크나이저는 문장을 토큰으로 나눈다
토크나이저는 문장을 숫자로 바꾼다
토크나이저는 반복되는 조각을 찾는다
토크나이저는 자주 나오는 조각을 합친다
토크나이저는 병합 규칙을 차례로 적용한다
토크나이저는 새 문장을 같은 규칙으로 나눈다
서브워드 토큰은 작은 조각에서 시작한다
서브워드 토큰은 자주 나오는 조각을 기억한다
서브워드 토큰은 긴 단어를 짧게 표현한다
서브워드 토큰은 처음 보는 단어도 나눌 수 있다
자주 나오는 조각은 하나의 토큰이 된다
자주 나오는 어미는 하나의 토큰이 된다
자주 나오는 조사는 하나의 토큰이 된다
자주 나오는 표현은 병합 후보가 된다
한국어 문장은 조사와 어미가 반복된다
한국어 문장은 비슷한 끝말이 반복된다
한국어 문장은 같은 표현이 자주 나온다
한국어 문장은 띄어쓰기와 단어 조각을 함께 가진다
작은 모델은 반복되는 패턴을 학습한다
작은 모델은 다음 토큰을 예측한다
작은 모델은 문장의 흐름을 배운다
작은 모델은 토큰열을 한 칸씩 읽는다
BPE는 가장 자주 붙는 쌍을 고른다
BPE는 고른 쌍을 새 토큰으로 합친다
BPE는 병합 순서를 기억한다
BPE는 긴 문장을 더 짧은 토큰열로 바꾼다
BPE는 반복되는 데이터에서 잘 드러난다
BPE는 드문 표현보다 잦은 표현을 먼저 합친다
오늘 우리는 토크나이저를 배운다
오늘 우리는 서브워드 토큰을 살펴본다
오늘 우리는 BPE 병합 과정을 본다
오늘 우리는 문자 토큰과 BPE 토큰을 비교한다
문장을 토큰으로 바꾸면 모델이 읽을 수 있다
문장을 숫자로 바꾸면 모델이 계산할 수 있다
토큰을 다시 문자로 바꾸면 사람이 읽을 수 있다
토큰열을 짧게 만들면 문맥을 더 넓게 볼 수 있다
반복되는 데이터는 BPE 학습에 잘 맞는다
반복되는 표현은 병합 후보가 된다
반복되는 조각은 더 큰 토큰이 된다
반복되는 어미와 조사는 좋은 예시가 된다
학습 데이터가 짧으면 BPE 효과가 작게 보인다
학습 데이터가 반복되면 BPE 효과가 크게 보인다
이름 데이터는 대부분 두 글자라 BPE에 약하다
문장 데이터는 반복 표현이 많아 BPE에 잘 맞는다
""".strip()

END = "</w>"
DEMO_TEXTS = (
    "토크나이저는 문장을 토큰으로 나눈다",
    "서브워드 토큰은 자주 나오는 조각을 기억한다",
    "한국어 문장은 조사와 어미가 반복된다",
    "작은 모델은 반복되는 패턴을 학습한다",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="반복 표현이 있는 한국어 문장으로 BPE 토크나이저와 작은 GPT를 학습합니다."
    )
    parser.add_argument(
        "--input",
        default=None,
        help="한 줄에 하나씩 적힌 학습 데이터 파일. 생략하면 내장 BPE 문장 데이터를 사용합니다.",
    )
    parser.add_argument("--steps", type=int, default=50, help="GPT 학습 스텝 수")
    parser.add_argument("--samples", type=int, default=20, help="생성할 샘플 수")
    parser.add_argument("--temperature", type=float, default=0.5, help="샘플링 온도")
    parser.add_argument("--seed", type=int, default=42, help="난수 시드")
    parser.add_argument("--merges", type=int, default=60, help="BPE pair 병합 횟수")
    parser.add_argument("--block-size", type=int, default=16, help="최대 토큰 문맥 길이")
    args = parser.parse_args()

    if args.steps < 0:
        parser.error("--steps는 0 이상이어야 합니다.")
    if args.samples < 0:
        parser.error("--samples는 0 이상이어야 합니다.")
    if args.temperature <= 0:
        parser.error("--temperature는 0보다 커야 합니다.")
    if args.merges < 0:
        parser.error("--merges는 0 이상이어야 합니다.")
    if args.block_size <= 0:
        parser.error("--block-size는 1 이상이어야 합니다.")

    return args


def load_docs(path):
    if path is None:
        return [line.strip() for line in DEFAULT_DOCS.splitlines() if line.strip()]

    if not os.path.exists(path):
        raise SystemExit(f"입력 파일을 찾을 수 없습니다: {path}")

    with open(path, encoding="utf-8") as f:
        docs = [line.strip() for line in f if line.strip()]

    if not docs:
        raise SystemExit("입력 데이터가 비어 있습니다.")

    return docs


def merge_pair(tokens, pair, merged):
    out = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            out.append(merged)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def strip_end_marker(token):
    return token.replace(END, "")


class BPETokenizer:
    def __init__(self, docs, num_merges):
        self.char_vocab = sorted(set("".join(docs)))
        self.merges = []

        corpus = [list(doc) + [END] for doc in docs]
        surface_vocab = set(self.char_vocab)

        for _ in range(num_merges):
            pair_counts = {}
            for tokens in corpus:
                for pair in zip(tokens, tokens[1:]):
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

            if not pair_counts:
                break

            pair, count = sorted(pair_counts.items(), key=lambda item: (-item[1], item[0]))[0]
            merged = pair[0] + pair[1]
            self.merges.append((pair, merged, count))
            corpus = [merge_pair(tokens, pair, merged) for tokens in corpus]

            surface = strip_end_marker(merged)
            if surface:
                surface_vocab.add(surface)

        for tokens in corpus:
            for token in tokens:
                surface = strip_end_marker(token)
                if surface:
                    surface_vocab.add(surface)

        chars = list(self.char_vocab)
        subwords = sorted(surface_vocab - set(chars), key=lambda tok: (len(tok), tok))
        self.vocab = chars + subwords
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}

    def apply_merges(self, text):
        missing = sorted(set(text) - set(self.char_vocab))
        if missing:
            raise ValueError(f"입력 데이터에 없는 문자: {', '.join(missing)}")

        tokens = list(text) + [END]
        for pair, merged, _count in self.merges:
            tokens = merge_pair(tokens, pair, merged)
        return tokens

    def encode_pieces(self, text):
        pieces = []
        for token in self.apply_merges(text):
            surface = strip_end_marker(token)
            if surface:
                pieces.append(surface)
        return pieces

    def encode(self, text):
        return [self.token_to_id[token] for token in self.encode_pieces(text)]

    def decode(self, token_ids):
        return "".join(self.id_to_token[token_id] for token_id in token_ids)

    def describe_merges(self, limit=10):
        return self.merges[:limit]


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


def matrix(nout, nin, std=0.08):
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


def init_model(vocab_size, block_size):
    n_layer = 1
    n_embd = 16
    n_head = 4
    head_dim = n_embd // n_head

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
    config = {
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_head": n_head,
        "head_dim": head_dim,
        "block_size": block_size,
    }
    return state_dict, params, config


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


def gpt(token_id, pos_id, keys, values, state_dict, config):
    tok_emb = state_dict["wte"][token_id]
    pos_emb = state_dict["wpe"][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(config["n_layer"]):
        # 1) 멀티 헤드 어텐션 블록
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f"layer{li}.attn_wq"])
        k = linear(x, state_dict[f"layer{li}.attn_wk"])
        v = linear(x, state_dict[f"layer{li}.attn_wv"])
        keys[li].append(k)
        values[li].append(v)

        x_attn = []
        for h in range(config["n_head"]):
            hs = h * config["head_dim"]
            q_h = q[hs : hs + config["head_dim"]]
            k_h = [ki[hs : hs + config["head_dim"]] for ki in keys[li]]
            v_h = [vi[hs : hs + config["head_dim"]] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(config["head_dim"]))
                / config["head_dim"] ** 0.5
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(config["head_dim"])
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

    return linear(x, state_dict["lm_head"])


def print_merge_demo(tokenizer):
    print("--- BPE merge 목록 ---")
    merges = tokenizer.describe_merges()
    if not merges:
        print("(merge 없음)")
        return

    for i, (pair, merged, count) in enumerate(merges, 1):
        print(f"{i:2d}. {pair!r} -> {merged!r} | 빈도 {count}")


def print_token_demo(tokenizer, docs):
    print("--- BPE 토크나이징 데모 ---")
    shown = set()

    for text in DEMO_TEXTS:
        shown.add(text)
        print_token_line(tokenizer, text)

    for doc in docs:
        if doc in shown:
            continue
        try:
            if len(tokenizer.encode_pieces(doc)) < len(doc):
                print("BPE 효과 예시:")
                print_token_line(tokenizer, doc)
                return
        except ValueError:
            continue


def print_token_line(tokenizer, text):
    try:
        raw = tokenizer.apply_merges(text)
        pieces = tokenizer.encode_pieces(text)
        token_ids = tokenizer.encode(text)
        decoded = tokenizer.decode(token_ids)
    except ValueError as exc:
        print(f"- {text}: 오류 - {exc}")
        return

    print(
        f"- {text}: char {len(text)}개 -> BPE {len(pieces)}개 | "
        f"raw {raw} | pieces {pieces} | ids {token_ids} | decode {decoded}"
    )


def train(docs, tokenizer, bos, state_dict, params, config, num_steps):
    learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
    m = [0.0] * len(params)
    v = [0.0] * len(params)

    if num_steps == 0:
        print("학습 건너뜀: --steps 0")
        return

    for step in range(num_steps):
        doc = docs[step % len(docs)]
        tokens = [bos] + tokenizer.encode(doc) + [bos]
        n = min(config["block_size"], len(tokens) - 1)

        keys = [[] for _ in range(config["n_layer"])]
        values = [[] for _ in range(config["n_layer"])]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values, state_dict, config)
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

    print()


def sample(tokenizer, bos, state_dict, config, num_samples, temperature):
    print("--- 추론: BPE 토큰으로 생성한 한국어 문장 조각 ---")
    for sample_idx in range(num_samples):
        keys = [[] for _ in range(config["n_layer"])]
        values = [[] for _ in range(config["n_layer"])]
        token_id = bos
        token_ids = []

        for pos_id in range(config["block_size"]):
            logits = gpt(token_id, pos_id, keys, values, state_dict, config)
            probs = softmax([logit / temperature for logit in logits])
            token_id = random.choices(range(bos + 1), weights=[p.data for p in probs])[0]
            if token_id == bos:
                break
            token_ids.append(token_id)

        print(f"샘플 {sample_idx + 1:2d}: {tokenizer.decode(token_ids)}")


def main():
    args = parse_args()
    random.seed(args.seed)

    docs = load_docs(args.input)
    tokenizer = BPETokenizer(docs, args.merges)
    random.shuffle(docs)

    bos = len(tokenizer.vocab)
    vocab_size = bos + 1
    state_dict, params, config = init_model(vocab_size, args.block_size)

    print(f"문서 수: {len(docs)}")
    print(f"초기 문자 어휘 크기: {len(tokenizer.char_vocab)}")
    print(f"BPE merge 수: {len(tokenizer.merges)} / 요청 {args.merges}")
    print(f"최종 BPE 어휘 크기: {len(tokenizer.vocab)}")
    print(f"모델 어휘 크기(+BOS): {vocab_size}")
    print(f"파라미터 수: {len(params)}")

    print_merge_demo(tokenizer)
    print_token_demo(tokenizer, docs)

    train(docs, tokenizer, bos, state_dict, params, config, args.steps)
    sample(tokenizer, bos, state_dict, config, args.samples, args.temperature)


if __name__ == "__main__":
    main()
