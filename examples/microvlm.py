"""
순수 파이썬만으로 작은 VLM을 학습하고 추론하는 가장 작은 예제.
이 파일 하나가 전체 알고리즘입니다.
나머지는 전부 속도와 편의의 문제입니다.

9x9 RGB 격자 이미지를 보고 한글 캡션을 생성하는 microVLM.
"""

import math
import os
import random

random.seed(42)


# 데이터셋: 런타임에 작은 합성 이미지를 만듭니다.
# 이미지는 9x9 RGB 격자이고, 캡션은 "{위치} {색상} {도형}" 형식입니다.
GRID = 9
IMAGE_SIZE = GRID * GRID * 3

POSITIONS = [
    ("왼쪽", 2),
    ("가운데", 4),
    ("오른쪽", 6),
]
COLORS = [
    ("빨간", (1.0, 0.0, 0.0), "R"),
    ("초록", (0.0, 1.0, 0.0), "G"),
    ("파란", (0.0, 0.0, 1.0), "B"),
]
SHAPES = ["네모", "동그라미", "십자"]


def shape_points(shape, cx, cy=4):
    points = []
    if shape == "네모":
        for y in range(cy - 1, cy + 2):
            for x in range(cx - 1, cx + 2):
                points.append((x, y))
    elif shape == "동그라미":
        for y in range(cy - 2, cy + 3):
            for x in range(cx - 2, cx + 3):
                if (x - cx) ** 2 + (y - cy) ** 2 <= 4:
                    points.append((x, y))
    elif shape == "십자":
        for d in range(-2, 3):
            points.append((cx + d, cy))
            points.append((cx, cy + d))
    return [(x, y) for x, y in points if 0 <= x < GRID and 0 <= y < GRID]


def make_example(position, color, shape):
    pos_name, cx = position
    color_name, rgb, mark = color
    caption = f"{pos_name} {color_name} {shape}"
    pixels = [0.0] * IMAGE_SIZE
    ascii_grid = [["." for _ in range(GRID)] for _ in range(GRID)]

    for x, y in shape_points(shape, cx):
        base = (y * GRID + x) * 3
        pixels[base + 0] = rgb[0]
        pixels[base + 1] = rgb[1]
        pixels[base + 2] = rgb[2]
        ascii_grid[y][x] = mark

    return {
        "caption": caption,
        "pixels": pixels,
        "ascii": ["".join(row) for row in ascii_grid],
    }


dataset = [
    make_example(position, color, shape)
    for position in POSITIONS
    for color in COLORS
    for shape in SHAPES
]
random.shuffle(dataset)
print(f"합성 데이터 수: {len(dataset)}")


# 토크나이저: 캡션 문자열을 정수 토큰열로 바꾸고, 다시 문자로 되돌립니다.
# 한글 음절과 공백 하나가 문자 단위 토큰 하나가 됩니다.
uchars = sorted(set("".join(example["caption"] for example in dataset)))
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
block_size = 16
n_head = 4
head_dim = n_embd // n_head
vision_hidden = 12


def matrix(nout, nin, std=0.08):
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]


state_dict = {
    "vision_fc1": matrix(vision_hidden, IMAGE_SIZE, std=0.06),
    "vision_fc2": matrix(n_embd, vision_hidden, std=0.08),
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


# 모델 구조: 이미지를 시각 토큰으로 바꾸고, GPT식 디코더가 다음 글자 logits를 만듭니다.
# 시각 토큰은 각 transformer layer의 attention 앞쪽에 prefix key/value로 들어갑니다.
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def linear_sparse_pixels(pixels, w):
    # 배경 픽셀 0은 선형층에 기여하지 않으므로 건너뛰어 순수 파이썬 실행을 줄입니다.
    active = [(i, pixel) for i, pixel in enumerate(pixels) if pixel != 0.0]
    return [sum(wo[i] * pixel for i, pixel in active) for wo in w]


def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def vision_encoder(pixels):
    x = linear_sparse_pixels(pixels, state_dict["vision_fc1"])
    x = [xi.relu() for xi in x]
    x = linear(x, state_dict["vision_fc2"])
    return rmsnorm(x)


def image_prefix(visual_token):
    keys, values = [], []
    prefix = rmsnorm(visual_token)
    for li in range(n_layer):
        keys.append([linear(prefix, state_dict[f"layer{li}.attn_wk"])])
        values.append([linear(prefix, state_dict[f"layer{li}.attn_wv"])])
    return keys, values


def vlm(token_id, pos_id, keys, values):
    tok_emb = state_dict["wte"][token_id]
    pos_emb = state_dict["wpe"][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        # 1) 시각 prefix를 포함한 멀티 헤드 어텐션 블록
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


def encode_caption(caption):
    return [BOS] + [stoi[ch] for ch in caption] + [BOS]


def decode_tokens(tokens):
    return "".join(uchars[token_id] for token_id in tokens if token_id != BOS)


# Adam 옵티마이저와 그 상태 버퍼
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params)
v = [0.0] * len(params)


# 학습
num_steps = int(os.getenv("MICROVLM_STEPS", "1000"))
for step in range(num_steps):
    example = dataset[step % len(dataset)]
    tokens = encode_caption(example["caption"])
    n = min(block_size, len(tokens) - 1)

    visual_token = vision_encoder(example["pixels"])
    keys, values = image_prefix(visual_token)
    losses = []
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = vlm(token_id, pos_id, keys, values)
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


# 추론: 학습한 모델이 이미지마다 한글 캡션을 생성합니다.
temperature = float(os.getenv("MICROVLM_TEMPERATURE", "0.5"))
num_samples = int(os.getenv("MICROVLM_SAMPLES", "9"))

print("\n--- 추론: 이미지 캡션 생성 ---")
for sample_idx, example in enumerate(dataset[:num_samples]):
    visual_token = vision_encoder(example["pixels"])
    keys, values = image_prefix(visual_token)
    token_id = BOS
    sample = []

    for pos_id in range(block_size):
        logits = vlm(token_id, pos_id, keys, values)
        probs = softmax([logit / temperature for logit in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(token_id)

    print(f"\n샘플 {sample_idx + 1:2d} | 정답: {example['caption']}")
    for row in example["ascii"]:
        print(row)
    print(f"생성: {decode_tokens(sample)}")
