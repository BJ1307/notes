"""Strategy v3.

What changed from v2 (see JOURNAL.md, "v3"):
  * quote mids sit ~0.12 sigma BELOW theo for every symbol, so the buy side carries more edge than the sell side.
    The slot is now any (symbol, side), chosen online by counterfactual PnL.
  * buy decisions at the bid (ask unknown) use a threshold b < mean_b - kappa * mean_spread, with kappa picked online
    as the best of a grid of counterfactual policies (each quote reveals what every threshold would have earned).
  * Mode F (line free) can now also BUY any symbol at k = 7: the side field leaves at c0+5 (bid known) and the price
    at c0+7 (ask known), so the limit theo - M protects us. On the slot symbol the decision is deferred until the
    ask is seen: fire if good, otherwise stall and the partial order simply becomes the staged slot (no fee).
  * optional OFF0: in Mode F speculate (6, order, SLOT) from the seq field -> k = 6 (never raced) on the slot
    symbol, both sides fully informed, at the cost of the any-symbol free shot.

States ("st"): free | hdr (header 6,order sent, decide at bid) | hdr0 (6,order,SLOT sent) | dfr / dfr0 (slot symbol,
deciding at the ask) | fbuy (buy on any symbol, price at c0+7) | staged (slot waits for its price) | busy (sending).
"""

FEE = 25


def infer_symbol(nsym, cut):
    L = ['    put("csym", "?")', f'    put("cdist", {cut})', '    put("n", len(get("syms", [])))']
    for i in range(nsym):
        L += [f'    if get("n") > {i}:',
              f'        put("s", get("syms")[{i}])',
              '        put("d", abs(fieldvalue() - theo(get("s"))) / max(0.000001, get(str("spr", get("s")), 1)))',
              '        if get("d") < get("cdist"):',
              '            put("csym", get("s"))',
              '            put("cdist", get("d"))']
    return "\n".join(L)


def choose_slot(ind, nsym, sides):
    L = ['put("best", -1000000000)', 'put("n", len(get("syms", [])))']
    for i in range(nsym):
        L += [f'if get("n") > {i}:', f'    put("s", get("syms")[{i}])']
        for side in sides:
            key = "vs" if side == "ask" else "vb"
            L += [f'    if get(str("{key}", get("s")), 0) > get("best"):',
                  f'        put("best", get(str("{key}", get("s")), 0))',
                  '        put("slot", get("s"))',
                  f'        put("sside", "{side}")']
    return "\n".join(ind + l for l in L)


def gen(PW=0.88, Q=100, UMULT=1.0, KAPPAS=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2), M=0.0,
        KDEF=0.4, WARM=30, FREE_SHOT=True, FBUY=True, DEFER=True, OFF0=False, CROSS=True, XMULT=1.0,
        SIDES=("ask", "bid"), DR=1.3, DA=300, NSYM=6, CUT=8, VA=0.02, FB=0.0, KSHIFT=0.0, FBAUTO=False, FBMAX=20, FBA=0.002, XFB=True, LOG=False, DEFALL=False, KDA=0.0,
        SC=True, PW9=0.8, SCM=1.0, CAP9=40.0, CHASE=True, CPW=0.9, CH3=16.0, CHI=16.0, CL4=30.0, CABORT=True, XD=True, CFCH=True, FBCUM=False, FBN0=300,
        PWAUTO=False, H0=0.1, HM=30, PW9M=1.0, CPWM=1.0, SELLTH=False, SM=0.0, DUMPL=False, DM=0.0, NODH=False):
    FEFF = 'get("feff")'
    # win probabilities. PWAUTO: an order loses for sure when the next quote of the same symbol goes live before it
    # arrives (JOURNAL C2), and that hazard is learned online per symbol: h8 / h10 / h11 count same-symbol gaps
    # of at most 8 / 10 / 11 clocks, which kill orders completing at k = 7 / 9 / 10.
    def _hz(key, s, mult):
        return f'({mult} * (1 - (get(str("{key}", {s}), 0) + {H0 * HM}) / (get(str("nq", {s}), 0) + {HM})))'
    S7, CS, SL = 'get("s7")', 'get("csym")', 'get("slot")'
    PW_7, PW_C = (_hz("h8", S7, 1.0), _hz("h8", CS, 1.0)) if PWAUTO else (PW, PW)
    PW9_7, PW9_S = (_hz("h10", S7, PW9M), _hz("h10", SL, PW9M)) if PWAUTO else (PW9, PW9)
    CPW_7, CPW_C = (_hz("h11", S7, CPWM), _hz("h11", CS, CPWM)) if PWAUTO else (CPW, CPW)
    FIRE_DFR = FEFF
    def LG(ind, tag, sym, side, seq):
        return (ind + f'log("ORD", clock(), "{tag}", {sym}, "{side}", {seq})\n') if LOG else ''
    B = lambda x: "true" if x else "false"
    # limit prices. Fills happen at the quote's price, so a limit at break-even never costs anything on the quote we
    # aim at; if that quote is replaced while the order is in flight, the order takes the new quote only if it is good.
    SP3 = f'get("th3") + {SM}' if SELLTH else 'fieldvalue()'
    SP4 = f'get("th3") + {SM}' if SELLTH else 'get("bid_price")'
    def DUMP(side, th):
        if DUMPL:
            return f'{th} - {DM}' if side == "bid" else f'{th} + {DM}'
        return f'0.01 * {th}' if side == "bid" else f'100 * {th} + 1000'
    def REC(ind, side, sym, lim, deff):
        """remember the order now leaving: symbol, limit, and the clock at which the exchange will match it"""
        if not NODH:
            return ''
        return (ind + f'put("ps{side}", {sym})\n' + ind + f'put("pe{side}", clock() + {deff})\n'
                + ind + f'put("pl{side}", {lim})\n')
    kap_cf = []
    for j, k in enumerate(KAPPAS):
        kap_cf += [
            f'        if get("b7") < get(str("mb", get("s7"))) - {k} * get(str("spr", get("s7"))):',
            '            if get("a7") <= 0 - ' + f'{M}:',
            f'                put(str("cb{j}", get("s7")), get(str("cb{j}", get("s7")), 0) + {PW_7} * (0 - get("a7")) * min(get("ask_qty"), {Q}) - {FEFF})',
            '            else:',
            f'                put(str("cb{j}", get("s7")), get(str("cb{j}", get("s7")), 0) - {FEFF})',
            '        else:',
            f'            put(str("cb{j}", get("s7")), get(str("cb{j}", get("s7")), 0) + get("scv") + get("chv"))',
        ]
    kap_best = ['        put("vbb", -1000000000)']
    for j, k in enumerate(KAPPAS):
        kap_best += [
            f'        if get(str("cb{j}", get("s7")), 0) > get("vbb"):',
            f'            put("vbb", get(str("cb{j}", get("s7")), 0))',
            f'            put(str("kb", get("s7")), {k})',
        ]
    kap_best += ['        put(str("vb", get("s7")), get("vbb"))']

    p = f'''# ---- PROSPECT v4 (generated) ----
if fieldname() != "idle":
    put(fieldname(), fieldvalue())
put("off", fieldoffset())
if {B(FBAUTO)}:
    put("feff", {FEE} - max(0, min({FBMAX}, get("fbe", {FB}))))
else:
    put("feff", {FEE} - {FB})

# ---- at the bid: which symbol is this, and is either side worth an order? -------------
if get("off") == 3 and get("type", "quote") == "quote":
{infer_symbol(NSYM, CUT)}
    put("sellopp", false)
    put("buyopp", false)
    if get("csym") != "?":
        put("th3", theo(get("csym")))
        put("b", fieldvalue() - get("th3"))
        put("u", {UMULT} * {FEFF} / ({PW_C} * max(1, get(str("sqb", get("csym")), 50) / max(1, get(str("nq", get("csym")), 1)))))
        put("sellopp", get("b") > get("u"))
        if get(str("nq", get("csym")), 0) >= {WARM} and get(str("vb", get("csym")), 0) > 0:
            put("buyopp", get("b") < get(str("mb", get("csym"))) - (get(str("kb", get("csym")), {KDEF}) + {KSHIFT}) * get(str("spr", get("csym"))))
    # an earlier order of ours that arrives after this quote went live (clock c0 - 1) is matched against THIS quote
    put("hita", {B(NODH)} and get("csym") != "?" and get("psask", "?") == get("csym") and get("peask", -1) >= clock() - 4)
    put("hitb", {B(NODH)} and get("csym") != "?" and get("psbid", "?") == get("csym") and get("pebid", -1) >= clock() - 4)
    if get("hita"):
        put("sellopp", false)
    if get("hitb"):
        put("buyopp", false)

# ---- end of quote: learn, and score every policy counterfactually ---------------------
if get("off") == 7 and get("type", "quote") == "quote":
    put("s7", fieldvalue())
    if not get(str("known", get("s7")), false):
        put(str("known", get("s7")), true)
        put("syms", push(get("syms", []), get("s7")))
    put("th7", theo(get("s7")))
    put("b7", get("bid_price") - get("th7"))
    put("a7", get("ask_price") - get("th7"))
    put("n7", get(str("nq", get("s7")), 0))
    if get("n7") > 0:
        # sell policy: fire when b > break-even unit edge
        if get("b7") > {UMULT} * {FEFF} / ({PW_7} * max(1, get(str("sqb", get("s7"))) / get("n7"))):
            put(str("vs", get("s7")), get(str("vs", get("s7")), 0) + {PW_7} * get("b7") * min(get("bid_qty"), {Q}) - {FEFF})
        # second chance (buy at the ask, k = 9) for a staged buy slot that did not fire at the bid
        put("scv", 0)
        if {B(SC)} and get("a7") <= 0 - {M} and {PW9_7} * (0 - get("a7")) * get(str("sqa", get("s7"))) / get("n7") > {SCM} * {FEFF}:
            put("scv", 0 - {FEFF})
            if (0 - get("a7")) * min(get("ask_qty"), {Q}) < {CAP9} * get(str("spr", get("s7"))):
                put("scv", {PW9_7} * (0 - get("a7")) * min(get("ask_qty"), {Q}) - {FEFF})
        # capped chase of a sell from a staged buy slot (dump + contiguous order, k = 10)
        put("chv", 0)
        put("es7", get("b7") * get(str("sqb", get("s7"))) / get("n7"))
        if {B(CHASE and CFCH)} and get("b7") > 0 and {CPW_7} * get("es7") > {FEE} + {FEFF} and get("es7") < {CH3} * get(str("spr", get("s7"))):
            put("chv", 0 - {FEFF})
            put("e7", get("b7") * min(get("bid_qty"), {Q}))
            if get("e7") < {CHI} * get(str("spr", get("s7"))) and (get("e7") > {CL4} or not {B(CABORT)}):
                put("chv", get("chv") + {CPW_7} * get("e7") - {FEE})
        # buy policies: fire when b < mean_b - kappa * spread; fill only if ask <= theo - M; otherwise second chance
{chr(10).join(kap_cf)}
{chr(10).join(kap_best)}
        # theo variance per clock (between quotes of this symbol)
        put("dt", clock() - get(str("lc", get("s7"))))
        if get("dt") <= 8:
            put(str("h8", get("s7")), get(str("h8", get("s7")), 0) + 1)
        if get("dt") <= 10:
            put(str("h10", get("s7")), get(str("h10", get("s7")), 0) + 1)
        if get("dt") <= 11:
            put(str("h11", get("s7")), get(str("h11", get("s7")), 0) + 1)
        if get("dt") > 0:
            put("inc", (get("th7") - get(str("lt", get("s7")))) * (get("th7") - get(str("lt", get("s7")))) / get("dt"))
            if get("n7") == 1:
                put(str("var", get("s7")), get("inc"))
            else:
                put(str("var", get("s7")), {1 - VA} * get(str("var", get("s7"))) + {VA} * get("inc"))
    if get("n7") > 0 and get("slot", "?") != "?":
        put("uu7", {UMULT} * get("feff") / ({PW_7} * max(1, get(str("sqb", get("s7"))) / get("n7"))))
        put("sv7", {PW_7} * get("b7") * min(get("bid_qty"), {Q}) - get("feff"))
        put("bv7", 0 - get("feff"))
        if get("a7") <= 0 - {M}:
            put("bv7", {PW_7} * (0 - get("a7")) * min(get("ask_qty"), {Q}) - get("feff"))
        put("brule", get(str("vb", get("s7")), 0) > 0 and get("b7") < get(str("mb", get("s7"))) - get(str("kb", get("s7")), {KDEF}) * get(str("spr", get("s7"))))
        put("vS", 0)
        if get("s7") == get("slot") and get("sside") == "ask" and get("b7") > get("uu7"):
            put("vS", get("sv7"))
        if get("s7") == get("slot") and get("sside") == "bid":
            if get("brule"):
                put("vS", get("bv7"))
            else:
                put("vS", get("scv") + get("chv"))
        put("vF", 0)
        if get("b7") > get("uu7"):
            put("vF", get("sv7"))
        elif get("s7") == get("slot") and get("sside") == "bid":
            put("vF", max(0, get("bv7")))
        elif get("brule"):
            put("vF", get("bv7"))
        if {B(FBCUM)}:
            put("fbn", get("fbn", 0) + 1)
            put("fbs", get("fbs", 0) + get("vF") - get("vS"))
            put("fbe", ({FB} * {FBN0} + get("fbs")) / ({FBN0} + get("fbn")))
        else:
            put("fbe", (1 - {FBA}) * get("fbe", {FB}) + {FBA} * (get("vF") - get("vS")))
    put("n7", get("n7") + 1)
    put(str("nq", get("s7")), get("n7"))
    put(str("sqb", get("s7")), get(str("sqb", get("s7")), 0) + min(get("bid_qty"), {Q}))
    put(str("sqa", get("s7")), get(str("sqa", get("s7")), 0) + min(get("ask_qty"), {Q}))
    put(str("mb", get("s7")), get(str("mb", get("s7")), 0) + (get("b7") - get(str("mb", get("s7")), 0)) / get("n7"))
    put(str("spr", get("s7")), get(str("spr", get("s7")), 0) + (get("ask_price") - get("bid_price") - get(str("spr", get("s7")), 0)) / get("n7"))
    put(str("lc", get("s7")), clock())
    put(str("lt", get("s7")), get("th7"))
    # the resting quote; a side is still live only if it was not mispriced at arrival (else it was raced)
    put(str("rb", get("s7")), get("bid_price"))
    put(str("rs", get("s7")), get("seq"))
    put(str("rq", get("s7")), get("bid_qty"))
    put(str("rlb", get("s7")), get("b7") < 0 and not (get("hita", false) and get("bid_price") >= get("plask", 0)))
    put(str("ra", get("s7")), get("ask_price"))
    put(str("raq", get("s7")), get("ask_qty"))
    put(str("rla", get("s7")), get("a7") > 0 and not (get("hitb", false) and get("ask_price") <= get("plbid", 0)))

if get("slot", "?") == "?" and len(get("syms", [])) > 0:
{choose_slot("    ", NSYM, SIDES)}

# ---- line state -------------------------------------------------------------------------
put("q", len(get("out", [])) == 0)
if get("st", "free") == "busy" and get("q"):
    put("st", "free")
put("ready", get("st", "free") == "staged" and get("q"))

{'if get("off") == 3:' + chr(10) + '    log("QS", get("seq"), get("st", "free"), get("sside", "?"), get("ready"))' if LOG else ''}
# ---- Mode F: speculative header ------------------------------------------------------------
if {B(FREE_SHOT)} and get("st", "free") == "free" and get("q") and get("slot", "?") != "?":
    if {B(OFF0)} and get("off") == 0:
        put("out", [6, "order", get("slot")])
        put("st", "hdr0")
    if not {B(OFF0)} and get("off") == 1:
        put("out", [6, "order"])
        put("st", "hdr")

# hdr: (6, order) on the line; at the bid choose: sell any symbol | defer on slot | buy any symbol | stage slot
if get("st", "free") == "hdr" and get("off") == 3:
    if get("sellopp"):
        put("out", [get("csym"), "ask", {Q}, {SP3}])
        put("st", "busy")
{REC('        ', 'ask', 'get("csym")', SP3, 4)}{LG('        ', 'Fsell', 'get("csym")', 'ask', 'get("seq")')}    elif {B(DEFER)} and get("csym") == get("slot") and get("sside") == "bid" and not get("hitb"):
        put("out", [get("slot")])
        put("dsym", get("slot"))
        put("st", "dfr")
    elif {B(DEFALL)} and get("csym") != "?" and get(str("nq", get("csym")), 0) >= {WARM} and get("b") < get(str("mb", get("csym"))) - (get(str("kb", get("csym")), {KDEF}) + {KDA}) * get(str("spr", get("csym"))):
        put("out", [get("csym")])
        put("dsym", get("csym"))
        put("st", "dfr")
    elif {B(FBUY)} and get("buyopp"):
        put("out", [get("csym"), "bid", {Q}])
        put("st", "fbuy")
    else:
{choose_slot("        ", NSYM, SIDES)}
        put("out", [get("slot"), get("sside"), {Q}])
        put("st", "staged")

if get("st", "free") == "dfr" and get("off") == 4:
    put("out", ["bid", {Q}])
if get("st", "free") == "dfr" and get("off") == 6:
    if get("ask_price") <= theo(get("dsym")) - {M} and (theo(get("dsym")) - get("ask_price")) * min({Q}, fieldvalue()) > {FIRE_DFR}:
        put("out", [theo(get("dsym")) - {M}])
{REC('        ', 'bid', 'get("dsym")', f'theo(get("dsym")) - {M}', 1)}{LG('        ', 'Fdfr', 'get("dsym")', 'bid', 'get("seq")')}        put("st", "busy")
    else:
        put("slot", get("dsym"))
        put("sside", "bid")
        put("st", "staged")

if get("st", "free") == "fbuy" and get("off") == 6:
    put("out", [theo(get("csym")) - {M}])
{REC('    ', 'bid', 'get("csym")', f'theo(get("csym")) - {M}', 1)}{LG('    ', 'Fbuy', 'get("csym")', 'bid', 'get("seq")')}    put("st", "busy")

# hdr0: (6, order, SLOT) on the line; k = 6 if this is the slot symbol
if get("st", "free") == "hdr0" and get("off") == 3:
    if get("csym") == get("slot") and get("sellopp"):
        put("out", ["ask", {Q}, {SP3}])
        put("st", "busy")
    elif get("csym") == get("slot") and get("sside") == "bid":
        put("out", ["bid", {Q}])
        put("st", "dfr0")
    else:
        put("out", [get("sside"), {Q}])
        put("st", "staged")
if get("st", "free") == "dfr0" and get("off") == 5:
    if fieldvalue() <= theo(get("slot")) - {M} and (theo(get("slot")) - fieldvalue()) * get(str("sqa", get("slot"))) / max(1, get(str("nq", get("slot")))) > {FIRE_DFR}:
        put("out", [theo(get("slot")) - {M}])
        put("st", "busy")
    else:
        put("st", "staged")

# ---- Mode S: the staged slot fires on an arriving quote of its symbol -----------------------
if get("ready") and get("off") == 3 and get("csym") == get("slot"):
    if get("sside") == "ask" and get("sellopp"):
        put("out", [{SP3}])
{REC('        ', 'ask', 'get("slot")', SP3, 4)}{LG('        ', 'Ssell', 'get("slot")', 'ask', 'get("seq")')}        put("st", "free")
        put("ready", false)
    elif get("sside") == "bid" and get("buyopp"):
        put("out", [get("th3") - {M}])
{REC('        ', 'bid', 'get("slot")', f'get("th3") - {M}', 4)}{LG('        ', 'Sbuy', 'get("slot")', 'bid', 'get("seq")')}        put("st", "free")
        put("ready", false)
    elif {B(CHASE)} and get("sside") == "bid" and get("b") > 0 and not get("hita"):
        # capped chase: a sell on the slot symbol that the slow competitor only reaches late.
        # dump the buy slot now (one fee, line free again); one clock later bid_qty shows the true edge:
        # send the sell contiguously (k = 10) only if the edge is inside the band the competitor leaves us.
        put("es", get("b") * get(str("sqb", get("csym")), 50) / max(1, get(str("nq", get("csym")), 1)))
        if {CPW_C} * get("es") > {FEE} + {FEFF} and get("es") < {CH3} * get(str("spr", get("csym"))):
            put("ready", false)
            if {B(CABORT)}:
                put("out", [{DUMP("bid", 'get("th3")')}])
{REC('                ', 'bid', 'get("csym")', DUMP("bid", 'get("th3")'), 4)}                put("st", "chs")
            else:
                put("out", [0.01 * get("th3"), 6, "order", get("csym"), "ask", {Q}, fieldvalue()])
{LG('                ', 'chase', 'get("csym")', 'ask', 'get("seq")')}                put("st", "busy")
if get("st", "free") == "chs" and get("off") == 4:
    put("e4", get("b") * min(fieldvalue(), {Q}))
    if get("e4") > {CL4} and get("e4") < {CHI} * get(str("spr", get("csym"))):
        put("out", [6, "order", get("csym"), "ask", {Q}, {SP4}])
{REC('        ', 'ask', 'get("csym")', SP4, 6)}{LG('        ', 'chase', 'get("csym")', 'ask', 'get("seq")')}        put("st", "busy")
    else:
{LG('        ', 'cdump', 'get("csym")', 'x', '0')}        put("st", "free")
if get("off") == 3:
    put("scq", {B(SC)} and get("ready") and get("csym") == get("slot") and get("sside") == "bid" and not get("hitb"))
if get("off") == 5 and get("scq", false):
    put("scq", false)
    if get("ready") and fieldvalue() <= theo(get("slot")) - {M} and {PW9_S} * (theo(get("slot")) - fieldvalue()) * get(str("sqa", get("slot"))) / max(1, get(str("nq", get("slot")))) > {SCM} * {FEFF}:
        put("out", [theo(get("slot")) - {M}])
{REC('        ', 'bid', 'get("slot")', f'theo(get("slot")) - {M}', 4)}{LG('        ', 'Sbuy9', 'get("slot")', 'bid', 'get("seq")')}        put("st", "free")
        put("ready", false)

# ---- theo crossing a live resting quote of the slot symbol (optimal stopping) ----------------
put("cx", false)
if {B(CROSS)} and get("off") < 0 and get("slot", "?") != "?" and (get("ready") or (get("st", "free") == "free" and get("q"))):
    put("lam", max(0.000001, get(str("nq", get("slot")), 1) / max(1, clock())))
    if not get("cx") and get(str("rlb", get("slot")), false) and (get("sside") == "ask" or not get("ready") or {B(XD)}):
        put("xq", min({Q}, get(str("rq", get("slot")))))
        put("e", (get(str("rb", get("slot"))) - theo(get("slot"))) * get("xq"))
        put("xf", {FEE})
        if {B(XFB)}:
            put("xf", get("feff"))
        if get("ready") and get("sside") != "ask":
            put("xf", get("xf") + {FEE})
        if get("e") > get("xf") and (get("e") - get("xf")) * (get("e") - get("xf")) > {XMULT} * {XMULT} * get(str("var", get("slot")), 0.01) * get("xq") * get("xq") / (2 * get("lam")):
            put("cx", true)
            put("xs", "ask")
            put("xp", get(str("rb", get("slot"))))
            put(str("rlb", get("slot")), false)
    if not get("cx") and get(str("rla", get("slot")), false) and (get("sside") == "bid" or not get("ready") or {B(XD)}):
        put("xq", min({Q}, get(str("raq", get("slot")))))
        put("e", (theo(get("slot")) - get(str("ra", get("slot")))) * get("xq"))
        put("xf", {FEE})
        if {B(XFB)}:
            put("xf", get("feff"))
        if get("ready") and get("sside") != "bid":
            put("xf", get("xf") + {FEE})
        if get("e") > get("xf") and (get("e") - get("xf")) * (get("e") - get("xf")) > {XMULT} * {XMULT} * get(str("var", get("slot")), 0.01) * get("xq") * get("xq") / (2 * get("lam")):
            put("cx", true)
            put("xs", "bid")
            put("xp", get(str("ra", get("slot"))))
            put(str("rla", get("slot")), false)
    if get("cx"):
        put("xl", get("xp"))
        if {B(SELLTH)} and get("xs") == "ask":
            put("xl", theo(get("slot")) + {SM})
        if {B(SELLTH)} and get("xs") == "bid":
            put("xl", theo(get("slot")) - {M})
        put("xe", 6)
        if get("ready") and get("sside") == get("xs"):
            put("xe", 4)
        elif get("ready"):
            put("xe", 7)
        if {B(NODH)}:
            if get("ready") and get("sside") != get("xs"):
                put(str("ps", get("sside")), get("slot"))
                put(str("pe", get("sside")), clock() + 4)
                if get("sside") == "bid":
                    put("plbid", {DUMP("bid", 'theo(get("slot"))')})
                else:
                    put("plask", {DUMP("ask", 'theo(get("slot"))')})
            put(str("ps", get("xs")), get("slot"))
            put(str("pe", get("xs")), clock() + get("xe"))
            put(str("pl", get("xs")), get("xl"))
        if get("ready") and get("sside") == get("xs"):
            put("out", [get("xl")])
{LG('            ', 'Xs', 'get("slot")', 'x', 'get(str("rs", get("slot")))')}            put("st", "free")
        elif get("ready") and get("sside") == "bid":
            put("out", [{DUMP("bid", 'theo(get("slot"))')}, 6, "order", get("slot"), get("xs"), {Q}, get("xl")])
{LG('            ', 'Xd', 'get("slot")', 'x', 'get(str("rs", get("slot")))')}            put("st", "busy")
        elif get("ready"):
            put("out", [{DUMP("ask", 'theo(get("slot"))')}, 6, "order", get("slot"), get("xs"), {Q}, get("xl")])
{LG('            ', 'Xd', 'get("slot")', 'x', 'get(str("rs", get("slot")))')}            put("st", "busy")
        else:
            put("out", [6, "order", get("slot"), get("xs"), {Q}, get("xl")])
{LG('            ', 'Xf', 'get("slot")', 'x', 'get(str("rs", get("slot")))')}            put("st", "busy")
        put("ready", false)

# ---- slot re-evaluation while staged: dump (one fee) if another (symbol, side) is clearly better ----
if get("ready") and get("off") < 0:
    put("keep", get("slot"))
    put("keeps", get("sside"))
    put("vkeep", get(str("vs", get("slot")), 0))
    if get("sside") == "bid":
        put("vkeep", get(str("vb", get("slot")), 0))
{choose_slot("    ", NSYM, SIDES)}
    if (get("slot") != get("keep") or get("sside") != get("keeps")) and get("best") > {DR} * get("vkeep") + {DA}:
        if get("keeps") == "ask":
            put("out", [{DUMP("ask", 'theo(get("keep"))')}])
            if {B(DUMPL)} and get(str("rb", get("keep")), 0) >= {DUMP("ask", 'theo(get("keep"))')}:
                put(str("rlb", get("keep")), false)
{REC('            ', 'ask', 'get("keep")', DUMP("ask", 'theo(get("keep"))'), 4)}        else:
            put("out", [{DUMP("bid", 'theo(get("keep"))')}])
            if {B(DUMPL)} and get(str("ra", get("keep")), 1000000000) <= {DUMP("bid", 'theo(get("keep"))')}:
                put(str("rla", get("keep")), false)
{REC('            ', 'bid', 'get("keep")', DUMP("bid", 'theo(get("keep"))'), 4)}{LG('        ', 'dump', 'get("keep")', 'x', '0')}        put("st", "free")
        put("ready", false)
    else:
        put("slot", get("keep"))
        put("sside", get("keeps"))

# ---- without the free shot: stage the slot directly when the line is free ----------------------
if not {B(FREE_SHOT)} and get("st", "free") == "free" and len(get("out", [])) == 0 and get("off") < 0 and get("slot", "?") != "?":
{choose_slot("    ", NSYM, SIDES)}
    put("out", [6, "order", get("slot"), get("sside"), {Q}])
    put("st", "staged")

{'if clock() % 25000 == 0 and get("slot", "?") != "?":' + chr(10) + '    log("STATE", clock(), get("slot"), get("sside"), get(str("kb", get("slot")), -1), get("fbe", -1), get(str("vs", get("slot")), 0), get(str("vb", get("slot")), 0))' if LOG else ''}
# ---- output -----------------------------------------------------------------------------
if len(get("out", [])) > 0:
    put("v", get("out")[0])
    put("out", pop(get("out")))
    data(get("v"))
else:
    idle
'''
    return p


if __name__ == "__main__":
    print(gen())
