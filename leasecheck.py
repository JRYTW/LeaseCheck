"""LeaseCheck 租約檢查器：RAG 核心。
五個步驟沿用課程 U3：分塊 → 嵌入 → 檢索 → 組裝 → 生成。檢索只用 NumPy。
生成這一步不讓模型自由發揮，只能從固定選項作答。同一條條款用兩種問法各問一次：
  問法一：三選一（牴觸／相符／沒有規定）。敏感，但容易誤報。
  問法二：先問「是不是同一件事」，再問「有沒有違反」。謹慎，但容易漏掉。
兩種都說違規 → 紅燈；只有一種說違規 → 黃燈，請人核對。
"""
import copy, json, pathlib, re
import numpy as np
import torch

ROOT = pathlib.Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMB_NAME = "intfloat/multilingual-e5-small"
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
RULES = json.loads((ROOT / "data/rules.json").read_text("utf-8"))
LABEL = {"R": "可能違規", "A": "請你核對", "O": "符合規定", "N": "查無規定，不判斷"}

CONFIG = {"chunk": "para", "k": 2}            # 由 evaluate.py 用調整組選出後覆寫
_cfg = ROOT / "results/config.json"
if _cfg.exists():
    CONFIG.update(json.loads(_cfg.read_text("utf-8")))


# ---------- 1 分塊 ----------
def make_chunks(mode):
    """point：一點一塊；para：一項一塊；sent：一句一塊。B 開頭是「不得記載」清單，去掉前綴後只留被禁止的約定。"""
    out = []
    for p in RULES["points"]:
        ban = p["id"].startswith("B")
        paras = p["paras"]
        if mode == "point":
            parts = ["".join(paras)]
        elif mode == "para":
            parts = paras
        else:
            parts = [s for x in paras for s in re.findall(r"[^。；]+[。；]", x)]
        for i, t in enumerate(parts, 1):
            out.append({"id": p["id"] + (f"-{i}" if len(parts) > 1 else ""), "point": p["id"], "title": p["title"],
                        "ban": ban, "full": t, "text": t.replace("不得記載", "", 1) if ban else t})
    return out


def cite(c):
    n = int(c["point"][1:])
    return f"不得記載事項第 {n} 點" if c["ban"] else f"應記載事項第 {n} 點（{c['title']}）"


# ---------- 2 嵌入、3 檢索 ----------
_embedder = None


def embed(texts, prefix):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMB_NAME, device=DEVICE)
    return _embedder.encode([prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False)


class Index:
    def __init__(self, mode=None):
        self.chunks = make_chunks(mode or CONFIG["chunk"])
        self.M = embed([c["text"] for c in self.chunks], "passage: ")

    def search(self, clauses, k=None):
        S = embed(clauses, "query: ") @ self.M.T
        return [[dict(self.chunks[j], score=float(s[j])) for j in np.argsort(-s)[: k or CONFIG["k"]]] for s in S]


# ---------- 4 組裝 ----------
# 示範用的是虛構的健身房契約，和租屋無關，不會洩漏答案
def _q_same(r, c):
    return f"【規定】和【條款】談的是不是同一件事？只看主題，不管內容是否一致。請回答「是」或「否」。\n\n【規定】{r}\n【條款】{c}\n\n回答："


def _q_break(r, c):
    return f"【條款】有沒有違反【規定】？請回答「有」或「沒」。\n\n【規定】{r}\n【條款】{c}\n\n回答："


def _q_ban(r, c):
    return f"契約中禁止出現以下約定。【條款】是不是作了這種約定？請回答「是」或「否」。\n\n【禁止的約定】{r}\n【條款】{c}\n\n回答："


_DEP, _FEE = "置物櫃押金最高不得超過五百元。", "會費於契約期間不得調漲。"
_REF = "會員於七日內取消契約者，業者應全額退費。"
_COACH, _OKREF = "業者應提供合格的教練。", "入會五日內取消者，全額退還會費。"
_USE, _WEEK = "會員應妥善使用器材。", ("契約期間至少一個月。", "本契約有效期間為一週。")
_STOP = ("業者應於三日前通知停課。", "業者得隨時停課，不另通知。")
_HURT = ("會員因懷孕或受傷得暫停會籍。", "會員受傷期間仍須照常繳費，不得暫停。")
_OWE = "會員積欠會費達三個月，經催告仍不繳納者，業者得終止契約。"
QUESTIONS = {
    "same": (_q_same, ("是", "否"), [((_DEP, "置物櫃押金為八百元。"), "是"), ((_FEE, "運動時請自備毛巾。"), "否"),
             ((_REF, _OKREF), "是"), ((_COACH, "淋浴間每日晚間十點關閉。"), "否"),
             ((_FEE, "業者得視成本提高會費。"), "是"), (("會員應遵守場館規則。", "停車場每小時收費二十元。"), "否"),
             (_STOP, "是"), ((_USE, "游泳池水溫維持二十八度。"), "否"), (_HURT, "是"),
             ((_DEP, "器材使用後請歸回原位。"), "否"), (_WEEK, "是"), ((_USE, "會員應自備水壺。"), "否")]),
    "break": (_q_break, ("有", "沒"), [((_DEP, "置物櫃押金為八百元。"), "有"), ((_DEP, "置物櫃押金為三百元。"), "沒"),
              ((_FEE, "業者得視成本提高會費。"), "有"), ((_REF, _OKREF), "沒"),
              ((_COACH, "教練均持有國家證照。"), "沒"), (_STOP, "有"),
              (_WEEK, "有"), ((_WEEK[0], "本契約有效期間為一年。"), "沒"), (_HURT, "有"),
              ((_OWE, "會員欠費達三個月，經通知仍未繳者，業者得終止契約。"), "沒"),
              ((_OWE, "會員遲繳會費十日，業者即得終止契約。"), "有"), (("業者應提供淋浴設備。", "業者於一樓設有淋浴間。"), "沒")]),
    "ban": (_q_ban, ("是", "否"), [(("會員不得要求退費。", "會費繳交後一律不退還。"), "是"),
            (("會員不得要求退費。", "會費每月五日前繳納。"), "否"),
            (("業者不負保管責任。", "置物櫃內物品遺失，本店概不負責。"), "是"),
            (("業者不負保管責任。", "置物櫃每日晚間清空。"), "否")]),
}


def build_prompt(kind, rule, clause, shots=None):
    f, _, ex = QUESTIONS[kind]
    msgs = []
    for a, b in ex[:shots]:
        msgs += [{"role": "user", "content": f(*a)}, {"role": "assistant", "content": b}]
    return msgs + [{"role": "user", "content": f(rule, clause)}]


# ---------- 5 生成 ----------
class LLM:
    def __init__(self, int4=False, batch=12):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.batch, self.prefix = batch, {}
        self.tok = AutoTokenizer.from_pretrained(LLM_NAME, padding_side="left")
        kw = dict(dtype=torch.float16 if DEVICE == "cuda" else torch.float32)
        if int4:
            from transformers import BitsAndBytesConfig
            kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
        self.model = AutoModelForCausalLM.from_pretrained(LLM_NAME, device_map=DEVICE, **kw).eval()

    def _ids(self, prompt):
        t = self.tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        return self.tok(t, add_special_tokens=False).input_ids

    @torch.inference_mode()
    def choose(self, prompts, words):
        """回傳每題選各個答案的機率。只比較指定答案的第一個字，所以不會答非所問。
        所有題目開頭的示範都一樣，只算一次並重複使用（KV cache），不必每題重算。"""
        ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in words]
        assert len(set(ids)) == len(ids)
        seqs = [self._ids(p) for p in prompts]
        n = min(len(s) for s in seqs) - 1
        n = next((i for i in range(n) if len({s[i] for s in seqs}) > 1), n)
        dev = self.model.device
        key = tuple(seqs[0][:n])
        if key not in self.prefix:
            self.prefix[key] = self.model(torch.tensor([key], device=dev), use_cache=True, logits_to_keep=1).past_key_values
        order, out = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])), [None] * len(seqs)
        for a in range(0, len(order), self.batch):
            part = order[a:a + self.batch]
            tails = [seqs[i][n:] for i in part]
            m = max(map(len, tails))
            x = torch.tensor([t + [self.tok.pad_token_id] * (m - len(t)) for t in tails], device=dev)
            mask = torch.tensor([[1] * (n + len(t)) + [0] * (m - len(t)) for t in tails], device=dev)
            cache = copy.deepcopy(self.prefix[key])
            cache.batch_repeat_interleave(len(part))
            z = self.model(x, attention_mask=mask, past_key_values=cache, use_cache=True).logits
            z = z[torch.arange(len(part)), torch.tensor([len(t) - 1 for t in tails], device=dev)][:, ids].float().softmax(-1).tolist()
            for i, q in zip(part, z):
                out[i] = q
        return out

    def yes(self, kind, pairs, shots=None):
        """每個 (規定, 條款) 回傳模型選第一個答案的機率。"""
        return [q[0] for q in self.choose([build_prompt(kind, r, c, shots) for r, c in pairs], QUESTIONS[kind][1])]


# ---------- 問法一：三選一 ----------
KINDS = "牴觸：條款的內容違反規定。\n相符：規定有提到同一件事，且條款沒有違反。\n沒有規定：規定沒有提到條款所說的事情。"
ASK = "請先回答「牴觸」「相符」或「沒有規定」，再用一句話說明理由。"
EX = [("置物櫃押金為八百元。", "牴觸。規定押金最高五百元，條款收八百元，超過上限。"),
      ("入會五日內取消者，全額退還會費。", "相符。規定七日內取消應全額退費，條款的做法一致。"),
      ("運動時請自備毛巾。", "沒有規定。這些規定都沒有提到毛巾。"),
      ("業者得於契約期間提高會費。", "牴觸。規定契約期間不得調漲會費，條款卻允許提高。")]
EX_RULES = ["會員得於入會後七日內取消契約，業者應全額退費。", "會費於契約期間不得調漲。", "置物櫃押金最高不得超過五百元。"]


def one_question(clause, rules, topic="內政部的住宅租賃契約規定"):
    def u(c, rs, t):
        src = "請只根據【規定】判斷" if rs else f"請根據你所知道的{t}判斷"
        body = "【規定】\n" + "\n".join(f"[{i}] {r}" for i, r in enumerate(rs, 1)) + "\n\n" if rs else ""
        return f"你是契約檢查助理。{src}【條款】屬於哪一類：\n{KINDS}\n\n{body}【條款】\n{c}\n\n{ASK}"
    msgs = []
    for c, a in EX:
        msgs += [{"role": "user", "content": u(c, EX_RULES if rules else None, "健身房契約規定")}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": u(clause, rules, topic)}]


def ask_once(llm, clauses, hits):
    """hits 給 None 時就是「沒有檢索」的對照組。「不符」是模型常用的說法，和「牴觸」合併計算。"""
    q = llm.choose([one_question(c, [h["full"] for h in hs] if hs else None) for c, hs in zip(clauses, hits)],
                   ["牴觸", "不符", "相符", "沒有規定"])
    return ["VON"[int(np.argmax([a + b, c, d]))] for a, b, c, d in q]


# ---------- 問法二：拆成兩個小問題。分數由模型給，結論由程式決定 ----------
def score_hits(llm, clauses, hits, shots=None):
    """替每段取回的規定加上 same（是不是同一件事）與 bad（有沒有違反）兩個機率。"""
    flat = [(h, c) for c, hs in zip(clauses, hits) for h in hs]
    for (h, _), p in zip(flat, llm.yes("same", [(h["text"], c) for h, c in flat], shots)):
        h["same"] = p
    for ban, kind in ((False, "break"), (True, "ban")):
        part = [(h, c) for h, c in flat if h["ban"] == ban]
        if part:
            for (h, _), p in zip(part, llm.yes(kind, [(h["text"], c) for h, c in part], shots)):
                h["bad"] = p
    return hits


def decide(hits):
    """依相關程度由高到低看：都不是同一件事 → 不判斷。禁止清單只能證明違規，不能證明符合。"""
    for h in sorted((h for h in hits if h["same"] >= 0.5), key=lambda h: -h["same"]):
        if h["bad"] >= 0.5:
            return "V", h
        if not h["ban"]:
            return "O", h
    return "N", None


def light(one, two):
    """紅 R：兩種問法都說違規。黃 A：只有一種說違規。綠 O：都說符合。其餘為 N，不判斷。"""
    n = (one == "V") + (two == "V")
    return "R" if n == 2 else "A" if n == 1 else "O" if one == two == "O" else "N"


def check(index, llm, clauses):
    hits = index.search(clauses)
    ones = ask_once(llm, clauses, hits)
    out = []
    for c, one, hs in zip(clauses, ones, score_hits(llm, clauses, hits)):
        two, h = decide(hs)
        h = h or max(hs, key=lambda x: x["same"])
        out.append({"clause": c, "label": light(one, two), "one": one, "two": two, "rule": h, "hits": hs})
    return out


# ---------- 把整份租約拆成條款 ----------
_NUM = re.compile(r"^\s*(第\s*[一二三四五六七八九十百\d]+\s*條|[（(]?[一二三四五六七八九十\d]+[)）、.．])\s*[:：、]?\s*")


def split_contract(text):
    """一行一條，去掉編號；同一條有好幾句時逐句檢查。回傳 [(編號, 句子)]。"""
    out, n = [], 0
    for line in text.splitlines():
        body = _NUM.sub("", line).strip()
        if len(body) < 5:
            continue
        n += 1
        parts = [s.strip() for s in re.findall(r"[^。；]+[。；]?", body) if len(s.strip()) >= 5]
        out += [(f"{n}" if len(parts) == 1 else f"{n}-{i}", s) for i, s in enumerate(parts, 1)]
    return out
