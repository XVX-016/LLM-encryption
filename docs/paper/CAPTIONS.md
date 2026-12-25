# Figure and table captions

1. [Traffic](traffic.svg). Decimal MB in both directions on identical fixed examples. Each bar excludes setup. Logs in results/raw are p10_base, p10_both, p13_fold and p19_upload, respectively.
2. [Latency](latency.svg) and [values](latency.md). Arithmetic means across p19_memory. Send includes encryption and writing, receive includes reading, decryption and plaintext round work. Component sums exclude server import, scheduling, embedding and classification. They are not elapsed times.
3. [VRAM](vram.svg). Full p19_memory run. The cumulative high preserves short spikes between end-of-input samples. Reserved and used pool traces nearly overlap. Neither measures total process memory. See [phase replay](../RESULTS_RETURN_5.md).
4. [Cost](cost.md). MEASURED local latency without tokenization, setup or network. Plaintext uses the median of per-input medians over 20 forwards. Hybrid uses one pass per example including embedding, IPC and classification. Only the fixed subset is paired. Bytes cover client/server transfer only.
5. [Weights](weights.md). P16 client-visible least squares, 32 rows per example including padding. Relative Frobenius error compares with public weights. Held-out maxima use the final 20 examples where available. Blank entries lack a holdout.
6. [Systems](comparison.md). Reported entries from p6_2 and the [reviewed ledger](../related_work.md). Hardware, model, security assumptions or timing boundaries differ or are unspecified. No speedup ratio is inferred.
