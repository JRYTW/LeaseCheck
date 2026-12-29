"""LeaseCheck 租約檢查器：Gradio 介面。執行：python app.py，然後開啟 http://127.0.0.1:7861"""
import html, sys, time
import gradio as gr
import leasecheck as L

INDEX, MODEL = None, None          # 只載入一次，每次檢查不重載
SAMPLE = (L.ROOT / "data/sample_contract.txt").read_text("utf-8")
MAX = 60
NAME = {"R": "可能違規", "A": "請你核對", "O": "符合規定", "N": "查無規定"}
WHY = {"R": "兩種問法都認為違反規定。", "A": "兩種問法的答案不同，請自己對照下面的規定。",
       "O": "兩種問法都認為符合規定。", "N": "取回的規定沒有提到這件事，所以不判斷。"}
HELP = {"R": "兩種問法都說違反規定。先看條文，再和房東討論。", "A": "兩種問法的答案不同。請自己對照條文。",
        "O": "兩種問法都說符合規定。", "N": "規定沒有提到這件事，所以不判斷。"}
# 每種結果有自己的形狀，不靠顏色也能分辨
SHAPE = {"R": '<rect x="6" y="6" width="36" height="36"/>', "A": '<path d="M24 5 45 43H3Z"/>',
         "O": '<circle cx="24" cy="24" r="20"/>', "N": '<path d="M4 34a20 20 0 0 1 40 0Z"/>'}


def load():
    global INDEX, MODEL
    if MODEL is None:
        INDEX, MODEL = L.Index(), L.LLM(int4="--int4" in sys.argv)


def shape(k):
    return f'<svg class="shape {k}" viewBox="0 0 48 48" aria-hidden="true">{SHAPE[k]}</svg>'


def card(no, r):
    k = r["label"]
    hits = sorted(r["hits"], key=lambda h: h is not r["rule"])
    if k == "N":
        body = "<p class='near'>最接近的規定：" + "、".join(L.cite(h) for h in hits) + "</p>"
    else:
        show = hits if k in "RA" else hits[:1]
        body = "".join(f"<div class='src'><b>{L.cite(h)}</b><p>{html.escape(h['full'])}</p></div>" for h in show)
    return (f"<article class='card {k}'><div class='mark'>{shape(k)}<b>{NAME[k]}</b></div><div class='body'>"
            f"<h3><span class='no'>{no}</span>{html.escape(r['clause'])}</h3><p class='why'>{WHY[k]}</p>{body}</div></article>")


def results(pairs, dt):
    """上方色塊顯示數量，點一下只看那一種。只用 CSS，不需要另外寫程式。"""
    n = {k: sum(r["label"] == k for _, r in pairs) for k in "RAON"}
    radio = "<input type='radio' name='lc-f' id='lc-all' checked>" + "".join(
        f"<input type='radio' name='lc-f' id='lc-{k}' {'' if n[k] else 'disabled'}>" for k in "RAON")
    tiles = "".join(f"<label for='lc-{k}' class='tile {k}{'' if n[k] else ' zero'}'>{shape(k)}<strong>{n[k]}</strong><span>{NAME[k]}</span></label>"
                    for k in "RAON")
    order = sorted(pairs, key=lambda x: "RAON".index(x[1]["label"]))
    return (f"<div class='res'>{radio}<div class='tiles' role='group' aria-label='依結果篩選'>{tiles}</div>"
            f"<div class='bar'><span>共 {len(pairs)} 句，花費 {dt:.1f} 秒。點色塊只看那一種。</span><label for='lc-all'>看全部</label></div>"
            + ("<p class='down'>可以傳給房東的訊息在最下面。</p>" if n["R"] else "") +
            f"<div class='list'>{''.join(card(a, r) for a, r in order)}</div></div>")


def message(pairs):
    """只放紅燈條款。黃燈要使用者自己核對過，再決定要不要加進去。"""
    red = [f"・{r['clause'].rstrip('。；')}" for _, r in pairs if r["label"] == "R"]
    if not red:
        return ""
    return ("您好，我在簽約前核對了內政部公告的「住宅租賃定型化契約應記載及不得記載事項」，"
            "以下條款可能和規定不同，想請您確認是否可以調整：\n" + "\n".join(red) + "\n謝謝您。")


GUIDE = ("<div class='guide'><h2>每一條會得到一個圖形</h2>" + "".join(
    f"<div class='row'>{shape(k)}<div><b>{NAME[k]}</b><p>{HELP[k]}</p></div></div>" for k in "RAON") + "</div>")
say = lambda t, kind="": f"<p class='say {kind}' role='status'>{t}</p>" if t else ""
HIDE = gr.update(value="", visible=False)


def run(text):
    items = L.split_contract(text or "")
    err = None
    if not items:
        err = "請先貼上租約條文，一條一行。也可以按「載入範例」試用。"
    elif len(items) > MAX:
        err = f"目前有 {len(items)} 句，一次最多檢查 {MAX} 句。請分成幾段貼上。"
    elif any(len(c) > 200 for _, c in items):
        err = "有一句超過 200 字。請在適當的地方加上句號或換行，再檢查一次。"
    if err:
        yield say(err, "err"), GUIDE, HIDE
        return
    yield "", (f"<div class='wait' role='status'><div class='dance'>{shape('R')}{shape('A')}{shape('O')}</div>"
               f"<p>正在比對 {len(items)} 句</p></div>"), HIDE
    try:
        t = time.perf_counter()
        res = L.check(INDEX, MODEL, [c for _, c in items])
        dt = time.perf_counter() - t
    except Exception as e:                              # 失敗時給訊息，不給錯誤堆疊
        print("ERROR", repr(e))
        yield say("檢查沒有完成，你的條文還在上面。請稍後再按一次「開始檢查」。", "err"), GUIDE, HIDE
        return
    pairs = [(n, r) for (n, _), r in zip(items, res)]
    m = message(pairs)
    ask = not m and any(r["label"] == "A" for r in res)
    note = say("沒有條款被標成紅色方塊。黃色三角形請先對照規定，再決定要不要問房東。") if ask else ""
    yield note, results(pairs, dt), gr.update(value=m, visible=bool(m))


def power(bill, kwh, price):
    if not bill or not kwh or bill <= 0 or kwh <= 0:
        return say("請填入台電帳單的總金額與總度數，兩者都要大於 0。", "err")
    cap = bill / kwh
    if not price or price < 0:
        return f"<div class='verdict'>{shape('N')}<div><h3>這期每度最多 {cap:.2f} 元</h3><p>{bill:g} 元 ÷ {kwh:g} 度。填入房東的收費就能比較。</p></div></div>"
    over = price > cap + 0.005
    head = f"超過上限，每度多收 {price - cap:.2f} 元" if over else "沒有超過上限"
    top = max(cap, price)
    bar = lambda name, v, c: f"<div class='meter'><span>{name}</span><i class='{c}' style='width:{v / top * 60:.1f}%'></i><b>{v:.2f} 元</b></div>"
    return (f"<div class='verdict'>{shape('R' if over else 'O')}<div><h3>{head}</h3>"
            f"{bar('每度上限', cap, 'cap')}{bar('房東收費', price, 'R' if over else 'O')}"
            f"<p>依據：應記載事項第 6 點，每度電費不得超過當期每度平均電價。</p></div></div>")


# 標題圖：用方形、三角形、圓形拼成的一排房子
STREET = """<svg class="street" viewBox="0 0 560 240" preserveAspectRatio="xMidYMax meet" aria-hidden="true">
<circle cx="470" cy="62" r="46" fill="#F2B51D"/>
<path d="M0 130 60 60 120 130Z" fill="#F2B51D"/><rect y="130" width="120" height="110" fill="#C9281C"/><path d="M42 240v-44a18 18 0 0 1 36 0v44Z" fill="#141414"/>
<path d="M130 100a50 50 0 0 1 100 0Z" fill="#C9281C"/><rect x="130" y="100" width="100" height="140" fill="#fff"/><circle cx="180" cy="142" r="22" fill="#141414"/><path d="M180 120a22 22 0 0 1 0 44Z" fill="#F2B51D"/><rect x="164" y="190" width="32" height="50" fill="#1F47A3"/>
<rect x="240" y="150" width="8" height="90" fill="#141414"/><circle cx="244" cy="146" r="30" fill="#2C8C5A"/>
<path d="M280 110V40L370 110Z" fill="#141414"/><rect x="280" y="110" width="90" height="130" fill="#F2B51D"/><rect x="298" y="132" width="22" height="22" fill="#141414"/><rect x="330" y="132" width="22" height="22" fill="#C9281C"/><rect x="298" y="166" width="22" height="22" fill="#C9281C"/><rect x="330" y="166" width="22" height="22" fill="#141414"/>
<path d="M380 240V130a90 90 0 0 1 90 -0V240Z" fill="#fff"/><path d="M380 130a45 45 0 0 1 90 0Z" fill="#C9281C"/><path d="M404 240v-60h42v60Z" fill="#141414"/>
<path d="M480 170 520 120 560 170Z" fill="#fff"/><rect x="480" y="170" width="80" height="70" fill="#C9281C"/><circle cx="520" cy="205" r="16" fill="#F2B51D"/></svg>"""
HERO = f"""<header class="hero"><div class="words"><h1>LeaseCheck</h1><p class="lead">簽約前，先檢查租約</p>
<p>逐條和內政部公告的規定比對，並附上條文原文。規定版本：{L.RULES['version']}。</p></div>{STREET}</header>
<p class="legal">結果只供參考，不是法律意見；沒標紅也不代表一定合法。有疑問可撥 1950 消費者服務專線。</p>"""

CSS = """
:root{--ink:#141414;--paper:#F4F4F1;--blue:#1F47A3;--R:#C9281C;--A:#F2B51D;--O:#1F7A4B;--N:#8B9097;--mute:#55585E}
html{scrollbar-gutter:stable}
body,gradio-app,.gradio-container{background:var(--paper)!important;color:var(--ink)}
.gradio-container{max-width:1240px!important;margin:0 auto!important;padding:0!important}
.gradio-container .main.fillable{padding:24px 32px 48px!important}
footer{display:none!important}
.gradio-container :is(h1,h2,h3,p,b,strong,span){color:inherit}
.gradio-container :is(h1,h2,h3,p){margin:0!important}
.html-container,.prose{padding:0!important}
.shape{width:48px;height:48px;flex:none;display:block}
.shape.R{fill:var(--R)}.shape.A{fill:var(--A)}.shape.O{fill:var(--O)}.shape.N{fill:var(--N)}
/* 標題 */
.hero,.hero *{color:#fff!important}
.hero{display:grid;grid-template-columns:1fr minmax(0,440px);background:var(--blue);border:2px solid var(--ink);overflow:hidden}
.hero .words{padding:20px 24px 20px 28px;align-self:center}
.hero h1{font-size:48px;line-height:1;font-weight:800;letter-spacing:-.02em}
.hero .lead{font-size:22px;font-weight:700;margin:8px 0 8px!important}
.hero p{font-size:15px;line-height:1.65}
.hero .street{width:100%;height:100%;max-height:180px;display:block;align-self:end}
.legal{font-size:14px;line-height:1.6;color:var(--ink);padding:10px 0 4px}
/* 分頁 */
.gradio-container button[role=tab]{font-size:17px!important;font-weight:700!important;color:var(--mute)!important;padding:10px 18px!important;border:0!important;background:transparent!important}
.gradio-container button[role=tab][aria-selected=true]{background:var(--ink)!important;color:#fff!important}
.gradio-container button[role=tab]::after{display:none!important}
/* 表單 */
#left{position:sticky;top:16px;align-self:flex-start}
.gradio-container .block{border-radius:0!important;box-shadow:none!important}
#box,#msg,.num{border:2px solid var(--ink)!important;background:#fff!important;padding:12px 14px!important}
#box textarea,#msg textarea{border:0!important;box-shadow:none!important;padding:4px 0!important;font-size:15px!important;line-height:1.75!important;background:#fff!important;color:var(--ink)!important;border-radius:0!important}
#box:focus-within,#msg:focus-within,.num:focus-within{outline:3px solid var(--blue);outline-offset:0}
#box label>span,#msg label>span,.num label>span,[data-testid=block-info]{font-size:15px!important;font-weight:700!important;color:var(--ink)!important;background:none!important;padding:0!important}
.num input{border:0!important;box-shadow:none!important;font-size:26px!important;font-weight:700!important;padding:4px 0!important;background:#fff!important;color:var(--ink)!important}
.gradio-container button.btn{border:2px solid var(--ink)!important;border-radius:0!important;box-shadow:none!important;font-size:17px!important;font-weight:700!important;min-height:52px;background:#fff!important;color:var(--ink)!important;transition:background .15s,color .15s}
.gradio-container button.btn:hover{background:var(--ink)!important;color:#fff!important}
.gradio-container button.btn.go{background:var(--blue)!important;color:#fff!important}
.gradio-container button.btn.go:hover{background:#163476!important}
.gradio-container button:focus-visible{outline:3px solid var(--A)!important;outline-offset:2px}
.say{font-size:15px;line-height:1.6;padding:12px 14px;border:2px solid var(--ink);background:#fff}
.say.err{background:var(--A);font-weight:700}
/* 說明 */
.guide{border:2px solid var(--ink);background:#fff}
.guide h2{font-size:22px;font-weight:800;padding:20px 24px}
.guide .row{display:flex;gap:20px;align-items:center;padding:18px 24px;border-top:2px solid var(--ink)}
.guide .row b{font-size:18px}.guide .row p{font-size:15px;line-height:1.6;color:var(--mute)}
/* 等待 */
.wait{border:2px solid var(--ink);background:#fff;min-height:320px;display:grid;place-content:center;justify-items:center;gap:20px;font-size:18px;font-weight:700}
.dance{display:flex;gap:18px}.dance .shape{animation:hop .9s ease-in-out infinite alternate}
.dance .shape:nth-child(2){animation-delay:.2s}.dance .shape:nth-child(3){animation-delay:.4s}
@keyframes hop{from{transform:translateY(10px)}to{transform:translateY(-14px)}}
/* 結果 */
.res>input{position:absolute;opacity:0;width:1px;height:1px;pointer-events:none}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);border:2px solid var(--ink);background:var(--ink);gap:2px}
.tile{display:grid;grid-template-columns:auto 1fr;align-items:center;column-gap:12px;padding:14px 16px;cursor:pointer;color:#fff}
.tile .shape{width:40px;height:40px;fill:#fff}.tile.A .shape,.tile.N .shape{fill:var(--ink)}
.tile :is(strong,span){color:inherit!important}
.tile strong{font-size:44px;line-height:1;font-weight:800;color:inherit}.tile span{grid-column:1/-1;font-size:16px;font-weight:700;margin-top:8px;color:inherit}
.tile.R{background:var(--R)}.tile.A{background:var(--A);color:var(--ink)}.tile.O{background:var(--O)}.tile.N{background:#D3D5D8;color:var(--ink)}
.tile.zero{cursor:default;background:#fff;color:var(--mute)}.tile.zero .shape{fill:var(--N)}
.res:has(#lc-R:checked) .tile:not(.R),.res:has(#lc-A:checked) .tile:not(.A),.res:has(#lc-O:checked) .tile:not(.O),.res:has(#lc-N:checked) .tile:not(.N){background:#fff;color:var(--ink)}
.res:has(#lc-R:checked) .card:not(.R),.res:has(#lc-A:checked) .card:not(.A),.res:has(#lc-O:checked) .card:not(.O),.res:has(#lc-N:checked) .card:not(.N){display:none}
.res:has(input:focus-visible) .tiles{outline:3px solid var(--blue);outline-offset:2px}
.bar{display:flex;justify-content:space-between;gap:16px;align-items:center;font-size:14px;color:var(--mute);padding:10px 0}
.bar label{font-weight:700;color:var(--blue);text-decoration:underline;cursor:pointer;visibility:hidden;white-space:nowrap}
.res:not(:has(#lc-all:checked)) .bar label{visibility:visible}
.res:has(#lc-R:checked) .tile:not(.R) .shape,.res:has(#lc-A:checked) .tile:not(.A) .shape,.res:has(#lc-O:checked) .tile:not(.O) .shape,.res:has(#lc-N:checked) .tile:not(.N) .shape{fill:var(--ink)}
.list{display:grid;gap:12px}
.card{display:grid;grid-template-columns:104px minmax(0,1fr);border:2px solid var(--ink);background:#fff}
.mark{display:flex;flex-direction:column;align-items:center;gap:8px;padding:18px 8px;border-right:2px solid var(--ink)}
.mark b{font-size:14px;color:var(--ink)}
.body{padding:14px 18px 16px}
.body h3{font-size:18px;line-height:1.5;font-weight:700}.no{display:inline-block;min-width:1.4em;margin-right:6px;color:var(--mute)}
.why{font-size:14px;line-height:1.6;color:var(--mute)!important;margin-top:2px!important}
.src{margin-top:10px;font-size:15px;line-height:1.65}.src b{font-size:14px;color:var(--blue)}.near{font-size:14px;color:var(--mute)!important;margin-top:4px!important}
/* 電費 */
.verdict{display:grid;grid-template-columns:auto 1fr;gap:28px;align-items:center;border:2px solid var(--ink);background:#fff;padding:28px}
.verdict .shape{width:112px;height:112px}.verdict h3{font-size:26px;font-weight:800;margin-bottom:12px!important}.verdict p{font-size:15px;color:var(--mute);line-height:1.6}
.meter{display:flex;align-items:center;gap:12px;margin-bottom:10px;font-size:15px}.meter span{width:4.5em;flex:none}.meter i{height:28px;display:block}
.meter i.cap{background:var(--ink)}.meter i.R{background:var(--R)}.meter i.O{background:var(--O)}.meter b{white-space:nowrap}
.num+.num{border-left:0!important}
.down{display:none;font-size:14px;font-weight:700;padding-bottom:10px!important}
.intro{font-size:16px;line-height:1.7}
@media(max-width:860px){
 .gradio-container .main.fillable{padding:12px 14px 32px!important}
 .hero{grid-template-columns:1fr}.hero .words{padding:24px 20px 16px}.hero h1{font-size:44px}.hero .lead{font-size:20px}.hero .street{max-height:104px}.hero .words{padding:18px 18px 10px}
 #main{flex-direction:column}#left{display:contents}#right{order:5}.form:has(#msg){order:9}.down{display:block}
 .form:has(.num){flex-direction:column!important;flex-wrap:nowrap!important}.num{width:100%!important}
 .num+.num{border-left:2px solid var(--ink)!important;border-top:0!important}
 .tiles{grid-template-columns:1fr 1fr}
 .card{grid-template-columns:1fr}.mark{flex-direction:row;justify-content:flex-start;padding:10px 14px;border-right:0;border-bottom:2px solid var(--ink)}.mark .shape{width:28px;height:28px}
 .verdict{grid-template-columns:1fr;padding:20px}.verdict .shape{width:72px;height:72px}.verdict h3{font-size:22px}
}
@media(prefers-reduced-motion:reduce){.dance .shape{animation:none}}
"""
FONT = ["Century Gothic", "Futura", "Microsoft JhengHei UI", "PingFang TC", "Noto Sans TC", "sans-serif"]   # 只用系統字型，不連外下載
LOOK = dict(css=CSS, theme=gr.themes.Base(font=FONT, radius_size=gr.themes.sizes.radius_none),
            js="() => document.body.classList.remove('dark')")          # 顏色有意義，固定用淺色
SCROLL = "() => {if (innerWidth <= 860) document.querySelector('#right').scrollIntoView({behavior:'smooth'})}"

with gr.Blocks(title="LeaseCheck 租約檢查器") as demo:
    gr.HTML(HERO)
    with gr.Tab("檢查租約"):
        with gr.Row(elem_id="main"):
            with gr.Column(scale=4, elem_id="left"):
                box = gr.Textbox(label="貼上租約條文，一條一行", lines=9, max_lines=9, placeholder="第一條 押金為……", elem_id="box")
                with gr.Row():
                    ex = gr.Button("載入範例", elem_classes="btn", min_width=110)
                    go = gr.Button("開始檢查", elem_classes=["btn", "go"], min_width=110, scale=2)
                note = gr.HTML("")
                msg = gr.Textbox(label="可以傳給房東的訊息（請先核對再使用）", lines=6, max_lines=30, visible=False,
                                 interactive=True, buttons=["copy"], elem_id="msg")
            with gr.Column(scale=7, elem_id="right"):
                out = gr.HTML(GUIDE)
    with gr.Tab("電費上限試算"):
        gr.HTML("<p class='intro'>租約寫「每度 6 元」時，要看當期帳單才知道有沒有超過。這一頁只做除法，不使用 AI。</p>")
        with gr.Row():
            b = gr.Number(1200, label="台電帳單總金額（元）", elem_classes="num")
            k = gr.Number(400, label="帳單總度數", elem_classes="num")
            p = gr.Number(6, label="房東每度收多少（元，可不填）", elem_classes="num")
        cal = gr.Button("試算", elem_classes=["btn", "go"])
        res = gr.HTML("")
    ex.click(lambda: SAMPLE, None, box, show_progress="hidden")
    go.click(None, js=SCROLL)
    go.click(run, box, [note, out, msg], show_progress="hidden")
    cal.click(power, [b, k, p], res, show_progress="hidden")

if __name__ == "__main__":
    print("載入模型中，約需 20 秒……")
    load()
    demo.launch(server_name="127.0.0.1", server_port=7861, **LOOK)
