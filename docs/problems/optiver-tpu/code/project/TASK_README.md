# Introduction

You are programming a Trading Processing Unit (TPU), a low-latency trading
device that interfaces directly with an electronic market.  The TPU reads live
quotes, and sends orders to buy or sell.  The TPU is very fast, and it can send
orders to the exchange before it's done reading a full quote. Competitors also
have TPUs, which you compete with to trade against attractive opportunities.

The TPU chip must be programmed with a TPU-specific programming language,
described in `LANGUAGE.md`. Your goal is to program the TPU to make as much
money as possible.

## The market

Every message you receive is a two-sided quote. A quote with fields

- `bid_price=10`
- `bid_qty=3`
- `ask_price=12`
- `ask_qty=2`

means that someone is willing to buy up to 3 contracts at price $10, and is
willing to sell up to 2 contracts at price $12. If we think the fair price
(`theo`) is $9, we should send an order to sell 3 contracts at price $10,
netting $3 of `edge`. However, competitors might send the same order as us.
Whoever gets their order in first will trade, and second place gets nothing.

The exchange charges a fee of $25 for every message you send.

# Communicating with the exchange

Market data arrives on the input line and your orders leave on the output line.
Both lines work the same way: on every discrete clock tick they carry either
`idle` or one `data` value.

**Quotes** follow this schema in fixed order:
```
seq | len | type | bid_price | bid_qty | ask_price | ask_qty | symbol
```

In addition to the fields we've already seen,
- `seq` is the index number for the message
- `len` is the length of the message
- `type` is the message type
- `symbol` is the asset being quoted

**Orders** follow this schema in fixed order:
```
len | type | symbol | side | qty | price
```

For your orders, `len` must be 6, `type` must be `"order"`, `side`
must be either `"bid"` (you buy) or `"ask"` (you sell), and `qty` must be a
positive number. An order that breaks any of these is rejected.

# Running

Open `tpu.html` in a web browser. Its editor starts with `examples/take.tpu`, a
working but unprofitable strategy program. Edit it, or paste in your own.

- **Check** to parse the program and report syntax errors.
- **Run** to run it over the day: emits your trades and total PnL.
- **Run first N orders** to watch the clocks around its first N orders.
- **Logs** to print only what the program logged.

**Stop** ends the current command. For any command, output longer than
400,000 characters is displayed on the page as its first and last 200,000
characters, cut at line boundaries.
**Download output** saves the complete output of the last command as a text
file; error messages are not included. **Load .tpu file** replaces the program
with a file's contents. **Save program** downloads the program as
`program.tpu`. The page keeps your program across reloads.

---

# Evaluation

You can run your program against the test data as many times as you want. The
test data has 4 symbols quoted for 500,000 clocks.  Your program should be
designed to maximize `edge - fees`, as output by **Run**.  Your submitted
program will be evaluated on out-of-sample data.

## Submission

Submit your resume for the Optiver Performance Researcher role, and you will receive an email link to upload your completed project. Submit a `.zip` of:
- Your `.tpu` program.
- A PDF writeup of your strategy and research process, **at most 3 pages.**
- An MP4 of you explaining one aspect of your strategy, or something you found interesting in your investigation, **at most 3 minutes.** We're looking for technical communication skills, not video production skills; a selfie phone video is fine.

Submissions are due by January 22, 2027 at 11:59pm local time.
