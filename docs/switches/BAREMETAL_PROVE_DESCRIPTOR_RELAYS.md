# BAREMETAL_PROVE_DESCRIPTOR_RELAYS

Set `BAREMETAL_PROVE_DESCRIPTOR_RELAYS=1` to extend the lockstep retry for missing descriptor dwords. The switch defaults to off and is part of the shader cache key.

The retry can carry a known empty wave mask through blocks that have one predecessor and jump unconditionally. It stops before a back edge, where the branch's SSA values can change. A stale dword can be replaced by zero only if the existing demanded-lanes proof finds that no lane reads its bits.

The synthetic shader test checks a direct branch, a branch through a jump block, and a case where EXEC would read the missing bits.
