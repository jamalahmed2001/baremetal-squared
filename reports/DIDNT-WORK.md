# DIDNT-WORK — do not re-land

Measured flat or regressive. Leave off the default path / do not re-merge as wins.

| Class | Why |
|---|---|
| OFFLOCK_PREP | wall regression (cleanfind / offlock) |
| TABLE_REUSE | flat / no cut (execute / steals2) |
| LIST_FAST | flat (steals2) |
| upload arena | flat (steals5) |
| 4-way dispatch IC | lift: Rosetta wall better without |
| TITLE yield | SIGABRT; offlock yield left stopped |
| #457 | (banned with lock-split experiments; leave as measured) |
| per-worker mirror APPLY | arch/mirror-per-worker blocked |
| SLOT_GROUP on the default path | remirror extract regresses STEADY |
| PACKET_SPLIT on the default path | executes 35→230, cbs 69→241, remirror 28→284 ms (g4 review); leave `VICTORY_PACKET_SPLIT` unset |
| TITLE-free submit encode | boot GPU timeouts (g4 class 3); piece-TITLE path only |
| MSC heap stride 32 / alias title slots | converter indexes `IRDescriptorTableEntry` at +24 only; offline proof `heap_stride_tests::converter_descriptor_table_stride_is_24_not_32`; no IRCompatibilityFlag for stride — do not delete the 24-byte mirror on this |

Prefer the fix with a passing gate when two disagree.
