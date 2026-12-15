# `BAREMETAL_VIEWS_RECLAIM`

Frees the descriptor view table's entries of memory views and constant buffer views that no view heap names any more.

## Default

Unset: off. An experiment (#53), expires 14 days after merge.

## Values

Set and not `0`: on.

## What it does

The view table keeps one entry for each distinct view the title makes. Views of a resource object are freed when the title releases the object. Memory views and constant buffer views have no object, so without this switch they stay for the run. In the world they grow the table by about 10,000 entries a second (`BAREMETAL_TRACE_MEMORY`, "Measured").

With the switch on, a sweep is requested after each 65,536 new entries of these kinds, at most once every 2 seconds. It runs on its own thread, one sweep at a time, and two sweeps' heap copies start at least 2 seconds apart however long a sweep takes; the title thread that made the view only wakes it. If a sweep panics, the thread logs a warning once and no sweep runs after it. The sweep copies the records in every live view heap with the kernel's checked copy (`vm_read_overwrite`), without the view table's lock. Then it passes over the table in slices of at most 2,048 entries visited and 256 freed, taking the table's lock once per slice and resting between slices. It frees the entries that two sweeps in a row found unnamed and that were not written between them; whether an entry was written is read when its slice visits it, so a view made or written while a sweep runs is kept. A freed entry takes a new generation, so a record the sweeps missed reads as a null view, never as another view. A view heap made or released during a sweep's heap copy ends that sweep before it frees anything (counted as given up); one made or released later needs no check, because the copy was already complete.

Guess (#53): the title keeps the records it binds in view heaps. The `view table` line of `BAREMETAL_TRACE_MEMORY` counts the memory and constant views written outside every view heap. If that count is not near zero, check the picture for missing (null) views. The same line splits the stale reads (records whose generation is not their entry's) into those of a generation the entry never had (garbage with the tag or torn reads; counted with the switch off too) and those of a freed generation, and of these the reads of the generation a sweep freed last (the entry not taken again since) and of those the ones within two sweeps of the free. A read of the last freed generation is a record the title still held although two heap copies in a row missed it, so with the switch on that count should stay 0. `dead views used` (also `dead_view_used` in the `BAREMETAL_TRACE_FRAME_TIME` line) counts the stale records a texture index source or an unordered access clear used; the first 32 are logged as warnings "dead view used" with the heap, entry, record words, the entry's generation and kind, and the frame.

Code: `crates/baremetal-gpu/src/descriptor/reclaim.rs`.
