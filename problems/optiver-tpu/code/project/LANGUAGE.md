# TPU language reference

## The clock

Every clock tick, the TPU:
- reads the next data value on the input line, if there is one
- runs your program once
- registers an output data value if your program instructs to do so. A registered
data value is sent on the output line the **following** clock

## Programs

A program is a file of expressions. Each expression produces a value.
The last value of a program gets registered to the output line, and so
must be either `data(value)` or `idle`.

## Values

Numbers (`42`, `-3`, `100.5`), strings (`"bid"`), booleans (`true`,
`false`), and lists. `idle` and `data(value)` are values too. Conditions must
be booleans. There is no `None`.

## Operations

| Category | Operation | Meaning |
|---|---|---|
| Input line | `fieldname()` | returns the input line field name, like `"bid_price"`, or `"idle"` |
| | `fieldvalue()` | returns the input line field value, like `6` or `"quote"`; an error on an idle clock |
| | `fieldoffset()` | returns the field's position in the quote: 0 for `seq` up to 7 for `symbol`, -1 on an idle |
| | `inputframe()` | returns this clock's input as a value, `idle` or `data(value)` |
| | `value(data(val))` | returns `val`; `value` unwraps a `data` |
| | `clock()` | returns the current clock number, from 0 |
| Output line | `data(value)` | registers `value`, if this is the last value of the program |
| | `idle` | registers an `idle`, if this is the last value of the program |
| Memory | `put(key, value)` | stores a value to memory, like `put("trade_decision", "buy")` |
| | `get(key)`, `get(key, default)` | fetches a value from memory, or `default` if nothing is stored |
| Lists | `[6, "quote", true]`, `list(a, b)` | makes a list |
| | `lst[i]`, `nth(lst, i)`, `nth(lst, i, default)` | returns element `i`, from 0; negative counts from the end |
| | `len(lst)` | returns the length of a list |
| | `pop(lst)` | returns a copy without the first element |
| | `push(lst, value)` | returns a copy with `value` appended |
| Control | `if`, `elif`, `else` | blocks; a block's value is that of its last expression |
| | `and`, `or`, `not` | combine conditions |
| Arithmetic | `+ - * / %` | arithmetic; `/` gives an integer when the division is exact |
| | `== !=` | compare any two values |
| | `< > <= >=` | compare numbers |
| | `min(a, ...)`, `max(a, ...)`, `abs(a)` | returns the smallest, the largest, the absolute value |
| Trading | `theo(symbol)` | returns the symbol's fair value now |
| Logging | `log(a, b, ...)` | records its arguments, separated by spaces; **Logs** prints them |
| | `str(a, b, ...)` | joins values into one string: `str("A", ",", 1)` is `"A,1"` |

## Blocks

An `if` block's value is that of its last statement. Without an `else`, an
`if` whose test is false produces no value: fine for a statement whose value
is not used, an error as the program's last value.
