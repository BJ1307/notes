"""Strategy v1 generator: one prestaged SELL slot on the slot symbol, fired the moment the bid arrives.

  * symbols are learned online from the symbol field; a quote's symbol is inferred at its bid_price field
    (offset 3) as the known symbol whose theo is nearest in relative terms
  * the slot order (6, "order", SLOT, "ask", 100) is staged and held; the price field is sent when
      - a new quote of SLOT shows bid - theo > U                      (arrival race, effective T = 7)
      - the resting SLOT quote's bid - theo > UX and its bid was not yet taken   (theo crossed a stale quote)
    the order fills at the quote's price for min(100, bid_qty)
"""
import sys

def gen(SLOT="LIBAI", U=0.5, UX=1.0, QX=25):
    return f'''# PROSPECT v1: prestaged sell slot on {SLOT}
# memory: quote fields by name; "syms" known symbols; per symbol s: "rb"+s resting bid, "rq"+s its qty, "rl"+s bid still live
if fieldname() != "idle":
    put(fieldname(), fieldvalue())

# learn symbols and the resting quote when a quote completes
if fieldname() == "symbol":
    if not get(str("known", fieldvalue()), false):
        put(str("known", fieldvalue()), true)
        put("syms", push(get("syms", []), fieldvalue()))
    put(str("rb", fieldvalue()), get("bid_price"))
    put(str("rq", fieldvalue()), get("bid_qty"))
    put(str("rl", fieldvalue()), get("bid_price") <= theo(fieldvalue()) and not get("fired_this", false))
    put("fired_this", false)

# infer the symbol when the bid arrives: the known symbol whose theo is nearest (relative)
if fieldoffset() == 3:
    put("csym", "?")
    put("cdist", 0.05)
    put("i", 0)
    put("n", len(get("syms", [])))
    if get("n") > 0:
        put("s", get("syms")[0])
        if abs(fieldvalue() - theo(get("s"))) / theo(get("s")) < get("cdist"):
            put("csym", get("s"))
            put("cdist", abs(fieldvalue() - theo(get("s"))) / theo(get("s")))
    if get("n") > 1:
        put("s", get("syms")[1])
        if abs(fieldvalue() - theo(get("s"))) / theo(get("s")) < get("cdist"):
            put("csym", get("s"))
            put("cdist", abs(fieldvalue() - theo(get("s"))) / theo(get("s")))
    if get("n") > 2:
        put("s", get("syms")[2])
        if abs(fieldvalue() - theo(get("s"))) / theo(get("s")) < get("cdist"):
            put("csym", get("s"))
            put("cdist", abs(fieldvalue() - theo(get("s"))) / theo(get("s")))
    if get("n") > 3:
        put("s", get("syms")[3])
        if abs(fieldvalue() - theo(get("s"))) / theo(get("s")) < get("cdist"):
            put("csym", get("s"))
            put("cdist", abs(fieldvalue() - theo(get("s"))) / theo(get("s")))
    if get("n") > 4:
        put("s", get("syms")[4])
        if abs(fieldvalue() - theo(get("s"))) / theo(get("s")) < get("cdist"):
            put("csym", get("s"))
            put("cdist", abs(fieldvalue() - theo(get("s"))) / theo(get("s")))

put("ready", get("staged", false) and len(get("out", [])) == 0)

# 1) arrival race: a new {SLOT} quote whose bid is above theo
if get("ready") and fieldoffset() == 3 and get("csym") == "{SLOT}":
    if fieldvalue() - theo("{SLOT}") > {U}:
        put("out", [fieldvalue()])
        put("staged", false)
        put("fired_this", true)
        put("ready", false)

# 2) theo crossed a resting {SLOT} bid that nobody has taken
if get("ready") and get(str("rl", "{SLOT}"), false):
    if (get(str("rb", "{SLOT}")) - theo("{SLOT}")) * get(str("rq", "{SLOT}")) > {QX} and get(str("rb", "{SLOT}")) - theo("{SLOT}") > {UX}:
        put("out", [get(str("rb", "{SLOT}"))])
        put(str("rl", "{SLOT}"), false)
        put("staged", false)
        put("ready", false)

# stage the next slot order as soon as the line is free
if len(get("out", [])) == 0 and not get("staged", false):
    put("out", [6, "order", "{SLOT}", "ask", 100])
    put("staged", true)

if len(get("out", [])) > 0 and (get("staged", false) == false or len(get("out")) > 0):
    put("v", get("out")[0])
    put("out", pop(get("out")))
    data(get("v"))
else:
    idle
'''

if __name__ == "__main__":
    print(gen())
