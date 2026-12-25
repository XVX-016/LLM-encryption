# Contribution options for review

These alternatives remain unselected. The comparisons use only rows in the [related-work table](related_work.md). The separate search leads need review before any novelty claim.

## Option A — Consumer GPU measurements

We characterize the time, memory and serialized communication of a two-process client-assisted BERT-Tiny implementation on a laptop GPU.

**Closest work.** THE-X already uses a BERT-Tiny client for activations and reports GLUE development accuracy. Its table row has no comparable end-to-end time or byte count. Safhire measures interactive inference for convolutional networks with integer arithmetic. Those results cannot establish the cost of our encrypted attention products.

**Open.** Establish whether measured communication and process separation add enough evidence to justify a systems paper. Test a real transport and a weak client before claiming that offload helps.

## Option B — Where to compute nonlinearities

We compare a measured client-side implementation with a conditional cost model for moving LayerNorm and GELU to the encrypted server.

**Closest work.** THE-X replaces multiple nonlinearities. THEMIS studies a non-interactive BERT-base schedule with substantial bootstrapping cost on a CPU. The batch, hardware and operator choices differ.

**Open.** A model alone cannot determine the best cut. Measure the extra encrypted operators, validated accuracy, peak storage and transfer costs at each proposed cut before claiming a crossover.

## Option C — Packing trade-offs

We quantify how splitting a feed-forward activation between ciphertexts affects rotations, memory, GPU latency and bytes on the same hardware and inputs.

**Closest work.** Terrazzo reports memory-sensitive GPU packing and tiling for large encrypted BERT batches. Perseus integrates CKKS packing and encrypted nonlinearities. The proposed comparison holds the small-model workload constant and includes client serialization.

**Open.** Repeat matched trials at controlled clocks. Check sensitivity to sequence length and client bandwidth in a future approved workload. No speedup against another system is inferred.
