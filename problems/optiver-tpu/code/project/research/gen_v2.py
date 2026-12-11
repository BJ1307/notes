"""Strategy v2.

Mode S (slot staged): an open order (6, "order", SLOT, "ask", 100) waits for its price.
    Arrival race: a new SLOT quote with bid - theo > U(SLOT)  -> send price = bid   (effective T = 7, gap penalty incl.)
    Theo crossing: the resting SLOT bid is still live and theo has fallen below it far enough (optimal stopping):
        e = (rb - theo) * rq ;  fire if e > FEE and (e - FEE)^2 > var(theo step) * rq^2 / (2 * lambda)
Mode F (no open order), entered after each fire:
    At a new quote's len field we start a CONTIGUOUS header (6, "order"); at the bid field we know the symbol:
      - any symbol whose bid - theo > U(sym): finish contiguously (sym, ask, 100, bid)  -> T = 7, no gap penalty
      - otherwise finish staging the slot (SLOT, ask, 100) -> Mode S (no fee wasted)
    A crossing in Mode F is sent as one full contiguous order.
U(sym) = FEE / (PWIN * mean(min(bid_qty, 100)))   [break-even unit edge], learned online.
SLOT = the symbol with the largest estimated sell-side value, re-chosen each time the slot is (re)staged.
"""

FEE = 25


def infer_symbol(var_bid="fieldvalue()"):
    lines = ['    put("csym", "?")', '    put("cdist", 0.05)', '    put("n", len(get("syms", [])))']
    for i in range(6):
        lines += [
            f'    if get("n") > {i}:',
            f'        put("s", get("syms")[{i}])',
            f'        if abs({var_bid} - theo(get("s"))) / theo(get("s")) < get("cdist"):',
            '            put("csym", get("s"))',
            f'            put("cdist", abs({var_bid} - theo(get("s"))) / theo(get("s")))',
        ]
    return "\n".join(lines)


def choose_slot():
    # slot = argmax over known symbols of accumulated sell value "val"+s ; default first known symbol
    lines = ['put("best", -1)', 'put("n", len(get("syms", [])))']
    for i in range(6):
        lines += [
            f'if get("n") > {i}:',
            f'    if get(str("val", get("syms")[{i}]), 0) > get("best"):',
            f'        put("best", get(str("val", get("syms")[{i}]), 0))',
            f'        put("slot", get("syms")[{i}])',
        ]
    return "\n".join(lines)


def gen(PWIN=0.88, UMULT=1.0, XMULT=1.0, FREE_SHOT=True, CROSS=True, VAR_DECAY=0.999):
    return f'''# ---- PROSPECT v2 (generated) ----
if fieldname() != "idle":
    put(fieldname(), fieldvalue())

# ---- online statistics -------------------------------------------------------------
# per-clock theo variance of the slot symbol (EWMA) for the optimal-stopping crossing rule
if get("slot", "?") != "?":
    put("th", theo(get("slot")))
    if get("slotprev", "?") == get("slot"):
        put("var", {VAR_DECAY} * get("var", 0.01) + {1 - VAR_DECAY:.6f} * (get("th") - get("thprev")) * (get("th") - get("thprev")))
    put("thprev", get("th"))
    put("slotprev", get("slot"))

if fieldname() == "symbol" and get("type", "quote") == "quote":
    put("sy", fieldvalue())
    if not get(str("known", get("sy")), false):
        put(str("known", get("sy")), true)
        put("syms", push(get("syms", []), get("sy")))
    put(str("nq", get("sy")), get(str("nq", get("sy")), 0) + 1)
    put(str("sq", get("sy")), get(str("sq", get("sy")), 0) + min(get("bid_qty"), 100))
    put(str("val", get("sy")), get(str("val", get("sy")), 0) + max(0, get("bid_price") - theo(get("sy"))) * min(get("bid_qty"), 100))
    # resting bid of this symbol; live only if nobody raced it at arrival
    put(str("rb", get("sy")), get("bid_price"))
    put(str("rq", get("sy")), get("bid_qty"))
    put(str("rl", get("sy")), get("bid_price") <= theo(get("sy")) and not get("raced", false))
    put("raced", false)

# break-even unit edge of a symbol s: FEE / (PWIN * mean qty)
# ---- symbol of the arriving quote, known at its bid --------------------------------
if fieldoffset() == 3 and get("type", "quote") == "quote":
{infer_symbol()}
    put("u", 1000000)
    if get("csym") != "?":
        put("u", {UMULT} * {FEE} / ({PWIN} * max(1, get(str("sq", get("csym")), 50) / max(1, get(str("nq", get("csym")), 1)))))
        put("sedge", fieldvalue() - theo(get("csym")))
        if get("sedge") > 0:
            put("raced", true)

put("free", len(get("out", [])) == 0 and not get("open", false))
put("ready", len(get("out", [])) == 0 and get("staged", false))

# ---- Mode F: contiguous header at the len field -------------------------------------
if {"true" if FREE_SHOT else "false"} and get("free") and fieldoffset() == 1 and len(get("syms", [])) > 0:
    put("out", [6, "order"])
    put("open", true)
    put("hs", true)
    put("free", false)

# ---- at the bid: finish the header contiguously, or turn it into the slot -------------
if get("hs", false) and fieldoffset() == 3:
    put("hs", false)
    if get("csym") != "?" and get("sedge", -1) > get("u"):
        put("out", push(push(push(push(get("out", []), get("csym")), "ask"), 100), fieldvalue()))
        put("open", false)
    else:
{choose_slot().replace(chr(10), chr(10) + "        ").join(["        ", ""])}
        put("out", push(push(push(get("out", []), get("slot")), "ask"), 100))
        put("staged", true)

# ---- Mode S: arrival race on the slot symbol ----------------------------------------
if get("ready") and fieldoffset() == 3 and get("csym") == get("slot", "?"):
    if get("sedge") > get("u"):
        put("out", [fieldvalue()])
        put("staged", false)
        put("open", false)
        put("ready", false)

# ---- theo crossing on the resting slot bid (optimal stopping with replacement risk) ---
if {"true" if CROSS else "false"} and get("slot", "?") != "?" and get(str("rl", get("slot")), false) and (get("ready") or (get("free") and fieldoffset() < 0)):
    put("e", (get(str("rb", get("slot"))) - theo(get("slot"))) * min(100, get(str("rq", get("slot")))))
    put("lam", max(0.000001, get(str("nq", get("slot")), 1) / max(1, clock())))
    if get("e") > {FEE} and (get("e") - {FEE}) * (get("e") - {FEE}) > {XMULT} * {XMULT} * get("var", 0.01) * min(100, get(str("rq", get("slot")))) * min(100, get(str("rq", get("slot")))) / (2 * get("lam")):
        put(str("rl", get("slot")), false)
        if get("ready"):
            put("out", [get(str("rb", get("slot")))])
            put("staged", false)
            put("open", false)
        else:
            put("out", [6, "order", get("slot"), "ask", 100, get(str("rb", get("slot")))])
        put("ready", false)
        put("free", false)

# ---- slot re-evaluation while staged: dump (one fee) if another symbol is clearly better ----
if get("ready") and fieldoffset() < 0 and get("slot", "?") != "?":
    put("keep", get("slot"))
{choose_slot().replace(chr(10), chr(10) + "    ").join(["    ", ""])}
    if get("slot") != get("keep") and get(str("val", get("slot")), 0) > 1.3 * get(str("val", get("keep")), 0) + 300:
        put("out", [100 * theo(get("keep")) + 1000])
        put("staged", false)
        put("open", false)
        put("ready", false)
        put("free", false)
    else:
        put("slot", get("keep"))

# ---- before any symbol is known, or if Mode F is off: stage the slot directly --------
if get("free") and fieldoffset() < 0 and get("slot", "?") != "?" and not {"true" if FREE_SHOT else "false"}:
{choose_slot().replace(chr(10), chr(10) + "    ").join(["    ", ""])}
    put("out", [6, "order", get("slot"), "ask", 100])
    put("open", true)
    put("staged", true)
if get("slot", "?") == "?" and len(get("syms", [])) > 0:
{choose_slot().replace(chr(10), chr(10) + "    ").join(["    ", ""])}

# ---- output -----------------------------------------------------------------------
if len(get("out", [])) > 0:
    put("v", get("out")[0])
    put("out", pop(get("out")))
    data(get("v"))
else:
    idle
'''


if __name__ == "__main__":
    print(gen())
