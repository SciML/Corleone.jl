# CorleoneGame examples

Games built with CorleoneGame that are **not** part of the benchmark library in
[`../library`](../library). Each example has its own directory with its Julia
file and is run from `lib/CorleoneGame`, e.g.,

```bash
julia --project=. examples/vascular/vascular.jl
```

No saved results are included; a run writes `output/` next to the case file.

## Retired library candidates

These models were developed as library candidates but were not included in the
library or the preprint. They use the same entry points as the library cases
(`single`, `multiple`, `synthetic`).

| Directory | Reason for retirement |
| --- | --- |
| [`geneticCode/`](geneticCode) | Abstract pool-tracking proxy for proofreading; decorative states; no primary source for the mechanism. |
| [`chemotaxis/`](chemotaxis) | No motility or receptor adaptation; exogenous attractant; duplicated the structure of proteinFolding. |
| [`vascular/`](vascular) | Resistance had no feedback on flow; Murray's law not used. |
| [`genomeSize/`](genomeSize) | Modeled expression burden rather than genome size; source did not support the mechanism. |
| [`collectiveMigration/`](collectiveMigration) | The group dispersed and the followers did not influence the leader (one outer round). |
