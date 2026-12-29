"""評估。tune：用 90 條調整條款選分塊方式與 k，寫入 config.json。test：做法固定後，對最後 60 條全新條款執行。
用法：python evaluate.py tune | test | int4 | speed [int4]
前兩輪的結果保留在 results/round1、round2；看過結果的條款一律改當調整用，不再拿來報告成績。
事先定好的指標：紅燈加黃燈抓到多少違規、紅燈有多少是真的、要請人核對幾條、沒有規定時有沒有亂判。
"""
import collections, json, sys, time
import numpy as np
import torch
import leasecheck as L

RES = L.ROOT / "results"
RES.mkdir(exist_ok=True)
read = lambda n: json.loads((L.ROOT / "data" / n).read_text("utf-8"))
MODES, KS = ("point", "para", "sent"), (1, 2, 3, 5)
save = lambda n, x: (RES / n).write_text(json.dumps(x, ensure_ascii=False, indent=1), "utf-8")
has = lambda h, x: any(key in h["full"] for key in x["key"])


def tally(items, pred):
    r = {l: sum(p == l for p, x in zip(pred, items) if x["label"] == l) for l in "VON"}
    m = collections.Counter(x["label"] + p for x, p in zip(items, pred))
    return {**r, "total": sum(r.values()), "n": len(items),
            "false_alarm": sum(p == "V" and x["label"] != "V" for x, p in zip(items, pred)), "matrix": dict(m)}


def no_ban_list(llm, items, hits):
    """拿掉禁止清單的特別處理：不得記載事項也直接用「有沒有違反」來問。"""
    flat = [(h["full"], x["clause"]) for x, hs in zip(items, hits) for h in hs]
    same, bad = iter(llm.yes("same", flat)), iter(llm.yes("break", flat))
    return [L.decide([dict(h, ban=False, same=next(same), bad=next(bad)) for h in hs])[0] for hs in hits]


def methods(llm, ix, items):
    """各種做法在同一批條款上的結果。final 是紅黃綠燈（R、A、O、N），其餘是 V、O、N。"""
    cl = [x["clause"] for x in items]
    few, res = L.score_hits(llm, cl, ix.search(cl), shots=6), L.check(ix, llm, cl)
    return {"no_rag": L.ask_once(llm, cl, [None] * len(cl)), "one": [r["one"] for r in res], "two": [r["two"] for r in res],
            "two_few": [L.decide(hs)[0] for hs in few], "two_no_ban": no_ban_list(llm, items, ix.search(cl)),
            "final": [r["label"] for r in res]}, res


def lights(items, pred):
    m = {c: {l: sum(p == c and x["label"] == l for x, p in zip(items, pred)) for l in "VON"} for c in "RAON"}
    v = sum(x["label"] == "V" for x in items)
    red = sum(m["R"].values())
    return {"matrix": m, "violations": v, "red_ok": m["R"]["V"], "red_all": red, "amber_ok": m["A"]["V"], "amber_all": sum(m["A"].values()),
            "caught": m["R"]["V"] + m["A"]["V"], "missed": m["O"]["V"] + m["N"]["V"], "need_human": sum(m["A"].values()), "n": len(items)}


def tune():
    items, table = read("clauses.json"), []
    cl, llm = [x["clause"] for x in items], L.LLM()
    for mode in MODES:
        ix = L.Index(mode)
        hits = L.score_hits(llm, cl, ix.search(cl, max(KS)))
        for k in KS:
            t = tally(items, [L.decide(hs[:k])[0] for hs in hits]); t.pop("matrix")
            table.append({"chunk": mode, "chunks": len(ix.chunks), "k": k, **t,
                          "hit": sum(any(has(h, x) for h in hs[:k]) for x, hs in zip(items, hits) if x["key"]),
                          "keyed": sum(bool(x["key"]) for x in items),
                          "chars": round(sum(len(h["text"]) for hs in hits for h in hs[:k]) / len(items))})
            print(table[-1])
    best = max(table, key=lambda r: (r["total"], -r["chars"]))      # 同分時選送出文字較少的
    L.CONFIG.update(chunk=best["chunk"], k=best["k"]); save("config.json", L.CONFIG)
    pred, _ = methods(llm, L.Index(), items)
    save("tune.json", {"grid": table, "best": best, "methods": {a: tally(items, p) for a, p in pred.items() if a != "final"}})
    print("選定", L.CONFIG, {a: tally(items, p)["total"] for a, p in pred.items() if a != "final"})
    seen = items + read("clauses_test2.json"); p, _ = methods(llm, L.Index(), seen)
    save("seen150.json", lights(seen, p["final"])); print("已看過的 150 條：", lights(seen, p["final"]))


def test(int4=False):
    items = read("clauses_final.json")
    llm, ix = L.LLM(int4=int4), L.Index()
    if int4:
        r = lights(items, [r["label"] for r in L.check(ix, llm, [x["clause"] for x in items])])
        save("test_int4.json", r); print(r); return
    pred, res = methods(llm, ix, items)
    rows = [{**x, **{m: p[i] for m, p in pred.items()}, "found": any(has(h, x) for h in r["hits"]), "shown": r["rule"]["id"],
             "shown_ok": has(r["rule"], x),
             "hits": [{a: (round(h[a], 3) if isinstance(h[a], float) else h[a]) for a in ("id", "score", "same", "bad")} for h in r["hits"]]}
            for i, (x, r) in enumerate(zip(items, res))]
    out = {a: tally(items, p) for a, p in pred.items() if a != "final"}
    out["final"] = lights(items, pred["final"])
    big = ix.search([x["clause"] for x in items], max(KS))
    out["hit"] = {k: sum(any(has(h, x) for h in hs[:k]) for x, hs in zip(items, big) if x["key"]) for k in KS}
    save("test.json", {"summary": out, "rows": rows})
    for a, b in out.items(): print(a, b)


def speed(int4=False):
    t = time.perf_counter(); llm = L.LLM(int4=int4); load = time.perf_counter() - t
    ix = L.Index(); cl = [x["clause"] for x in read("clauses.json")][:12]
    L.check(ix, llm, cl[:2]); ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter(); L.check(ix, llm, cl); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    t = time.perf_counter(); ix.search(cl[:1]); s = time.perf_counter() - t
    r = {"prec": "int4" if int4 else "fp16", "load_s": round(load, 1), "contract12_s": round(sorted(ts)[2], 2), "runs": [round(x, 2) for x in ts],
         "model_gb": round(llm.model.get_memory_footprint() / 1e9, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "search_ms": round(s * 1000)}
    print(r); save(f"speed_{r['prec']}.json", r)


if __name__ == "__main__":
    a = sys.argv[1]
    {"tune": tune, "test": test, "int4": lambda: test(True), "speed": lambda: speed("int4" in sys.argv)}[a]()
