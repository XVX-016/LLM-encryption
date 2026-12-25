"""T2.5 (CPU-OK): full multiplicative-depth recount and client-aided refresh plan.

Recounts depth per encoder layer including every plaintext matmul (Q, K, V,
attn_out, ffn_up, ffn_down) and the two ciphertext-ciphertext attention
matmuls (QK^T, probs@V), plus embedding LayerNorm, pooler dense and classifier
dense.  Builds a refresh schedule with at most 7 levels per segment and
computes bytes each way for ring 2^15 using the measured T1.9 depth-7 context
(Q limbs = 8, ringDim = 32768).

Self-check: recomputes all sums and byte counts against the formulas.
"""

import json
import os


def load_t1_9_depth7():
    path = "results/raw/t1_9.jsonl"
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("task") == "T1.9" and r.get("params", {}).get("depth") == 7:
                return r
    raise RuntimeError("no T1.9 depth 7 record")


def build_layer_table():
    # (name, kind, levels, critical_path, note)
    # Q, K, V are parallel takes on the same layer-input ciphertext.
    rows = [
        ("Q_proj", "plaintext_matmul", 1, True, "X @ Wq (128x128); 1/sqrt(head_dim) folded into Wq"),
        ("K_proj", "plaintext_matmul", 1, False, "X @ Wk (128x128); parallel with Q, joins for QK^T"),
        ("V_proj", "plaintext_matmul", 1, False, "X @ Wv (128x128); parallel with Q, joins for probs@V"),
        ("QK^T", "ciphertext_matmul", 1, True, "scores = Q @ K^T per head (32x64 @ 64x32)"),
        ("square", "ciphertext_mult", 1, True, "fixed-shift attention: (1 + z/R)^2; no row max, no exp"),
        ("probs@V", "ciphertext_matmul", 1, True, "per head A @ V (32x32 @ 32x64)"),
        ("attn_out_dense", "plaintext_matmul", 1, True, "ctx @ Wo (128x128); 1/R^2 and 1/max_seq_len folded"),
        ("LN_1", "approx", 9, True, "mean scale 1 + variance 1 + invsqrt poly 6 + normalise 1"),
        ("ffn_up", "plaintext_matmul", 1, True, "X @ W1 (128x512)"),
        ("GELU", "approx", 9, True, "BSGS Chebyshev degree 48: baby 3 + giant 6"),
        ("ffn_down", "plaintext_matmul", 1, True, "H @ W2 (512x128)"),
        ("LN_2", "approx", 9, True, "mean scale 1 + variance 1 + invsqrt poly 6 + normalise 1"),
    ]
    return rows


def main():
    t19 = load_t1_9_depth7()
    ring_dim = t19["params"]["ring_dim"]
    q_limbs = t19["params"]["q_limbs"]
    p_limbs = t19["params"]["p_limbs"]
    assert ring_dim == 1 << 15, ring_dim
    assert q_limbs == 8, q_limbs
    assert p_limbs == 3, p_limbs

    rows = build_layer_table()
    # Critical-path accounting: parallel K and V rows do not add depth.
    cond = 0
    table = []
    for name, kind, lv, on_path, note in rows:
        if on_path:
            cond += lv
        table.append({"op": name, "kind": kind, "levels": lv,
                      "on_critical_path": on_path, "depth_after": cond, "note": note})
    layer_depth = cond
    sum_all_ops = sum(r[2] for r in rows)
    assert layer_depth == 34, layer_depth
    assert sum_all_ops == 36, sum_all_ops

    # Backbone (T2.4 counted 28/layer: 2*9 LN + 9 GELU + 1 attention square).
    t24_layer = 28
    added_vs_t24 = layer_depth - t24_layer
    assert added_vs_t24 == 6

    emb_ln = 9
    pooler_dense = 1
    classifier_dense = 1
    depth_excl_tanh = emb_ln + 2 * layer_depth + pooler_dense + classifier_dense
    assert depth_excl_tanh == 79, depth_excl_tanh

    # ---- refresh schedule: segments with <= 7 levels ----
    # GELU = baby 3 + giant 6 is split after 3 giant steps; LN = (mean+variance 2)
    # + (invsqrt 6 + normalise 1).  Pooler+classifier segment leaves 5 levels
    # for the not-yet-approximated pooler tanh.
    schedule = [
        {"segment": 1, "part": "embeddings", "label": "emb LN mean+variance", "levels": 2},
        {"segment": 2, "part": "embeddings", "label": "emb LN invsqrt+normalise", "levels": 7},
        {"segment": 3, "part": "layer1", "label": "Q/K/V+QK^T+square+AV+Wo + LN1 mean+var", "levels": 7},
        {"segment": 4, "part": "layer1", "label": "LN1 invsqrt+normalise", "levels": 7},
        {"segment": 5, "part": "layer1", "label": "ffn_up + GELU baby 3 + giant 3", "levels": 7},
        {"segment": 6, "part": "layer1", "label": "GELU giant 3 + ffn_down + LN2 mean+var", "levels": 6},
        {"segment": 7, "part": "layer1", "label": "LN2 invsqrt+normalise", "levels": 7},
        {"segment": 8, "part": "layer2", "label": "Q/K/V+QK^T+square+AV+Wo + LN1 mean+var", "levels": 7},
        {"segment": 9, "part": "layer2", "label": "LN1 invsqrt+normalise", "levels": 7},
        {"segment": 10, "part": "layer2", "label": "ffn_up + GELU baby 3 + giant 3", "levels": 7},
        {"segment": 11, "part": "layer2", "label": "GELU giant 3 + ffn_down + LN2 mean+var", "levels": 6},
        {"segment": 12, "part": "layer2", "label": "LN2 invsqrt+normalise", "levels": 7},
        {"segment": 13, "part": "head", "label": "pooler dense + tanh (d_tanh<=5) + classifier dense", "levels": 2,
         "tanh_budget_left": 5},
    ]
    for s in schedule:
        assert s["levels"] <= 7, s
    per_part = {}
    for s in schedule:
        per_part[s["part"]] = per_part.get(s["part"], 0) + 1
    assert per_part["embeddings"] == 2
    assert per_part["layer1"] == 5
    assert per_part["layer2"] == 5
    assert per_part["head"] == 1
    n_segments = len(schedule)
    n_refreshes = n_segments - 1
    assert n_segments == 13 and n_refreshes == 12

    # Sum of earlier segments must equal depth consumed before the head segment.
    assert sum(s["levels"] for s in schedule[:-1]) == depth_excl_tanh - 2

    # ---- bytes at ring 2^15 ----
    coeff_bytes = 8
    poly_count = 2
    limb_bytes = ring_dim * coeff_bytes                       # 262144 B
    ct_limb_bytes = poly_count * limb_bytes                   # 524288 B
    fresh_ct_bytes = q_limbs * ct_limb_bytes                  # 4194304 B
    assert limb_bytes == 262144
    assert ct_limb_bytes == 524288
    assert fresh_ct_bytes == 4194304

    # Refresh segments are all segments except the last; server sends depleted
    # ct after k levels => (q_limbs - k) limbs; client returns fresh ct.
    s_to_c_refresh_bytes = 0
    c_to_s_refresh_bytes = 0
    refresh_rows = []
    for s in schedule[:-1]:
        k = s["levels"]
        limbs_left = q_limbs - k
        assert limbs_left >= 1
        down = limbs_left * ct_limb_bytes
        up = fresh_ct_bytes
        s_to_c_refresh_bytes += down
        c_to_s_refresh_bytes += up
        refresh_rows.append({"segment": s["segment"], "levels_used": k,
                             "limbs_after": limbs_left, "server_to_client_bytes": down,
                             "client_to_server_bytes": up})
    # Boundary transfers: initial input C->S fresh ct; final output S->C after 2 levels.
    input_upload_bytes = fresh_ct_bytes
    final_output_bytes = (q_limbs - 2) * ct_limb_bytes       # 6 limbs, tanh excluded from count
    c_to_s_total = input_upload_bytes + c_to_s_refresh_bytes
    s_to_c_total = s_to_c_refresh_bytes + final_output_bytes
    assert c_to_s_refresh_bytes == 12 * 4194304
    assert s_to_c_refresh_bytes == 19 * 524288
    assert c_to_s_total == 54525952
    assert s_to_c_total == 13107200

    result = {
        "task": "T2.5",
        "milestone": "M2",
        "model": "prajjwal1/bert-tiny",
        "n_layers": 2,
        "depth_accounting": {
            "per_encoder_layer_critical_path": layer_depth,
            "per_encoder_layer_sum_all_ops": sum_all_ops,
            "t24_per_encoder_layer_counted": t24_layer,
            "added_vs_t24": added_vs_t24,
            "embedding_layernorm": emb_ln,
            "pooler_dense": pooler_dense,
            "pooler_tanh": "not approximated in T2.4; depth d_tanh unknown, excluded",
            "classifier_dense": classifier_dense,
            "total_depth_excluding_tanh": depth_excl_tanh,
            "total_depth_formula": "9 + 2*34 + 1 + d_tanh + 1 = 79 + d_tanh",
        },
        "encoder_layer_table": table,
        "refresh_design": {
            "level_cap": 7,
            "refresh_rule": "client decrypts depleted ciphertext and re-encrypts it at top level (depth 7 context)",
            "segments_per_encoder_layer": 5,
            "segments_embedding": 2,
            "segments_head": 1,
            "total_segments": n_segments,
            "refresh_round_trips": n_refreshes,
            "schedule": schedule,
            "assumptions": [
                "one ciphertext per refresh each way; intermediate state ciphertexts needed to split LN/GELU are not counted",
                "attention clamp/valid mask and plaintext scalings folded or free as in T2.4",
                "pooler [CLS] selection folded into pooler dense weight",
                "pooler tanh not approximated; head segment has 5 spare levels so tanh<=5 adds no round",
            ],
        },
        "bytes_ring_2_15": {
            "ring_dim": ring_dim,
            "q_limbs_depth7_measured_t1_9": q_limbs,
            "p_limbs_depth7_measured_t1_9": p_limbs,
            "coefficient_bytes": coeff_bytes,
            "polynomials_per_ciphertext": poly_count,
            "limb_bytes": limb_bytes,
            "ciphertext_limb_bytes": ct_limb_bytes,
            "fresh_ciphertext_bytes": fresh_ct_bytes,
            "arithmetic": "32768*8=262144 B/limb; 2*262144=524288 B/ct limb; 8*524288=4194304 B fresh ct",
            "per_refresh_rows": refresh_rows,
            "refresh_server_to_client_bytes_total": s_to_c_refresh_bytes,
            "refresh_client_to_server_bytes_total": c_to_s_refresh_bytes,
            "input_upload_client_to_server_bytes": input_upload_bytes,
            "final_output_server_to_client_bytes_excl_tanh": final_output_bytes,
            "client_to_server_bytes_total": c_to_s_total,
            "server_to_client_bytes_total": s_to_c_total,
            "total_both_ways_bytes": c_to_s_total + s_to_c_total,
        },
    }
    os.makedirs("results/raw", exist_ok=True)
    with open("results/raw/t2_5.jsonl", "w") as f:
        f.write(json.dumps(result) + "\n")

    print("T25_LAYER_TABLE")
    for r in table:
        print(f"  {r['op']:<16} {r['kind']:<18} levels={r['levels']} path={r['on_critical_path']} depth_after={r['depth_after']}")
    print(f"T25_LAYER_SUMMARY critical_path={layer_depth} sum_all_ops={sum_all_ops} t24={t24_layer} added={added_vs_t24}")
    print(f"T25_TOTAL embedding_ln={emb_ln} layers=2*{layer_depth} pooler_dense={pooler_dense} classifier_dense={classifier_dense} total_excl_tanh={depth_excl_tanh} (+d_tanh)")
    print(f"T25_SEGMENTS total={n_segments} refreshes={n_refreshes} per_layer={per_part['layer1']} emb={per_part['embeddings']} head={per_part['head']}")
    for s in schedule:
        print(f"  seg{s['segment']:>2} [{s['part']}] levels={s['levels']} {s['label']}")
    print(f"T25_BYTES ring={ring_dim} q_limbs={q_limbs} limb={limb_bytes}B ct_limb={ct_limb_bytes}B fresh_ct={fresh_ct_bytes}B")
    print(f"T25_BYTES refresh_rows={len(refresh_rows)} S2C_refresh={s_to_c_refresh_bytes}B C2S_refresh={c_to_s_refresh_bytes}B")
    print(f"T25_TOTAL C2S={c_to_s_total}B ({c_to_s_total/1048576:.1f} MiB) S2C={s_to_c_total}B ({s_to_c_total/1048576:.1f} MiB) both={c_to_s_total+s_to_c_total}B")


if __name__ == "__main__":
    main()
