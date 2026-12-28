"""Sentence inventory for the P31 snapshot. Recheck evidence on source edits."""
from pathlib import Path
import csv
import hashlib
import re
from collections import Counter

# Evidence is scoped to the source lines reviewed. Historical status and
# commit IDs without a corresponding artifact remain unverified.
p19 = "p19_memory scripts/return5.py"
native = "fhe/r1.cpp model/pipeline.py"
p10 = "p10_base p10_both p10_compact p10_minimum p10_packed"
p15 = "p15_foldfull scripts/return3.py"
p18 = "p18_mem200 p18_mem872 scripts/return4.py"
p28 = "p28_hoist p28_scalar p19_upload scripts/return7.py"
sources = {
"README.md":{3:native+" docs/SPEC.md",**dict.fromkeys(range(14,19),native+" docs/SPEC.md"),
22:"Makefile scripts/comparison.py eval/cost_model.py",26:"fhe/CMakeLists.txt p19_memory",
34:"fhe/p18_build.py tests/test_numpy.py model/t2_1_baseline.py",38:"model/pipeline.py model/t2_1_baseline.py",
52:native+" p19_memory docs/BLOCKERS.md eval/cost_model.py"},
"RESULTS_RETURN.md":{13:native+" p4_3",16:"p4_3 p4_2",17:"p4_4",18:"p5_ln eval/cost_model.py",23:"p9 p4_3_single_1797900809211028800 scripts/audit9.py",
62:"r1 r2 r3 r4 scripts/stop_report.py",64:"p4_4 scripts/stop_report.py",99:"p4_4",101:"p6_1 model/gpu_baseline.py",103:"p03 p04",
**dict.fromkeys((131,133,135,137,139),"eval/cost_model.py t2_5 t1_8 p5_ln"),
147:"p4_4",148:"p5_ranges",149:"p4_3",161:"model/pipeline.py p4_3",164:native,
**dict.fromkeys(range(171,177),"p7_3"),183:"docs/verification.md p03_vendor"},
"RESULTS_RETURN_2.md":{12:"p9",13:p10+" p11_profile scripts/return2.py",14:p10,15:"p11_cpu scripts/scaling.py",16:"p12",44:"p9 p11_profile p10_base model/pipeline.py",
46:"scripts/audit9.py p9",50:native,52:"p9 scripts/audit9.py",56:p10+" scripts/return2.py",85:"p10_base fhe/r1.cpp",98:"p10_base",117:"p11_profile scripts/return2.py",131:"p11_profile scripts/return2.py",150:"p11_cpu",154:"p7_3",166:"p11_profile scripts/scaling.py",183:"scripts/scaling.py",185:"scripts/scaling.py",191:"p10_base",192:"p10_both p11_profile",193:"p9",205:p10+" scripts/return2.py",211:"p12 docs/verification.md"},
"RESULTS_RETURN_3.md":{12:p15,13:p15,14:p15+" p10_base p10_both p13_fold",15:"p13_fold p14_direct",16:"p16 scripts/ffn_fit.py",35:p15,50:p15+" p4_2 p13_fold",54:"fhe/r1.cpp p10_base",56:"fhe/r1.cpp",58:native,60:"fhe/r1.cpp",62:p15+" p13_fold p14_direct",66:"scripts/return3.py",99:"p13_fold p14_direct scripts/return3.py",133:"p16 scripts/ffn_fit.py",162:"p16 scripts/ffn_fit.py",166:"p6_2 docs/related_work.md",186:p15,199:"p13_fold p10_both",200:p15,201:p15},
"RESULTS_RETURN_4.md":{12:p19+" model/pipeline.py",13:p18,14:p18,15:"p19_upload p13_fold",16:"p21 docs/BLOCKERS.md",32:p19,42:p19+" scripts/return4.py",44:"fhe/p18_build.py",50:p18+" fhe/r1.cpp",67:p18,71:p18,86:"p13_fold p19_upload",88:"fhe/r1.cpp p19_upload",101:"p19_upload p19_host p19_slab_control",105:"p21",124:"docs/related_work.md",135:"scripts/return4.py",141:p18,142:"p19_upload"},
"RESULTS_RETURN_5.md":{10:p19,11:p19+" p24",27:"p23 Makefile",31:"fhe/p18_build.py",35:p19,37:"p24 results/raw/p24_idle.txt model/pipeline.py",52:"results/raw/p24.csv fhe/r1.cpp scripts/return5.py",83:p19,94:p19+" p6_1 p11_cpu",96:p19+" p10_base",102:p19+" docs/SPEC.md",103:"results/raw/p24.csv",104:"p16",116:"p23"},
"RESULTS_RETURN_6.md":{5:"fhe/r1.cpp",9:"scripts/return6.py docs/BLOCKERS.md",16:"scripts/return6.py docs/BLOCKERS.md"},
"RESULTS_RETURN_7.md":{5:p28+" model/pipeline.py",13:p28+" model/pipeline.py",17:p28,33:"fhe/r1.cpp scripts/return6.py",37:"docs/BLOCKERS.md",39:p28},
"CAPTIONS.md":{3:"p10_base p10_both p13_fold p19_upload scripts/return5.py",4:p19,5:p19+" fhe/r1.cpp",6:p19+" p6_1 p11_cpu",7:"p16 scripts/ffn_fit.py",8:"p6_2 docs/related_work.md"}}

# Table headers are keyed to the archived reports whose regenerated
# checksums matched. Do not infer support for narrative from those hashes.
tables = {
    "RESULTS_RETURN.md": {67:"r1 r2 r3 r4 scripts/stop_report.py",82:"p4_2 p4_3",87:"p4_4",
        105:"p6_2 docs/related_work.md",125:"eval/cost_model.py"},
    "RESULTS_RETURN_2.md": {38:"p9",58:p10,89:"p10_base",102:p10+" p11_profile",119:"p11_profile",
        133:"p11_profile",156:"p7_3",168:"scripts/scaling.py p11_cpu p11_profile"},
    "RESULTS_RETURN_3.md": {37:p15+" p10_base p10_both p13_fold p14_direct p4_3_single_1797900809211028800",
        68:"p10_base p10_both p13_fold p14_direct",91:"p13_fold p14_direct",101:"p13_fold p14_direct",
        135:"p16",168:"p6_2 docs/related_work.md",188:p15+" p10_base p10_both p13_fold"},
    "RESULTS_RETURN_4.md": {34:p19,38:p19,52:p18,75:"p13_fold p19_upload",
        94:"p19_host p19_upload p19_slab_control p13_fold",107:"p21",128:"p19_upload p13_fold p10_base p10_both"},
    "RESULTS_RETURN_5.md": {39:"results/raw/p24.csv",56:p19,66:p19+" p19_upload",72:p19,
        87:p19+" p6_1 p11_cpu p19_upload"}
}

pins = {
    "README.md": "930939443d946752d7f4c5a0a8782071f8477df6ab53e7681c4efa915fbb8143",
    "RESULTS_RETURN.md": "0488244009f0828ffaed3569b00447c72555319d1d941bf6668f97afb198e59e",
    "RESULTS_RETURN_2.md": "77ceb14f59b0bd638b15c5d90601deae94f7cfadecb19c80476b7b58f2e74269",
    "RESULTS_RETURN_3.md": "bec98de831db32098604d83fac349dfa88997281403958dee80644650b89808a",
    "RESULTS_RETURN_4.md": "a445947fb0c5e99374de811854683f115881e72932da740bec807cb18c2ce332",
    "RESULTS_RETURN_5.md": "72e5595340bd5bd335b40c41a74b86657511241df5e0a6d63cd3bdd50b924ac2",
    "RESULTS_RETURN_6.md": "6de665b70f7dbac324118b7828737c1b8303d6dcf7b3a96c771743071e05abd6",
    "CAPTIONS.md": "cc723c12d7f5e816ca5afc8d4a1fe61e05a072c68fd019fa27c1723cf8f9605a",
}

# Reviewed prose in hash-pinned documents. Positions are one-based
# (source line, sentence within line), independent of CSV ordering.
review_groups = {
    "README.md": [
        ([(34, 4)], "",
         "Unverified. Missing historical Windows package inventory"),
        ([(56, 2), (56, 4)], "",
         "Unverified. No third-party license inventory or archived Perseus license in this checkout"),
    ],
    "RESULTS_RETURN.md": [
        ([(14, 1)], "p4_2 p4_3 p9 docs/SPEC.md scripts/stop_report.py",
         "Fixed sample and full validation checked against G1 and G2"),
        ([(14, 2)], "p4_3_single_1797900809211028800 scripts/audit9.py docs/SPEC.md",
         "G3 covers sampled device use and native process RSS only"),
        ([(14, 3), (165, 1)], "eval/cost_model.py t2_5 t1_8 t1_9 p5_ln docs/SPEC.md",
         "Conditional model and omitted costs, no measured H1 run"),
        ([(14, 4)], "Makefile p23",
         "Archived v0.1 table reproduction with templates"),
        ([(23, 6)], "",
         "Unverified. Single-worker run completed with synchronization, but no controlled test isolates what prevented recurrence"),
        ([(23, 8)], "",
         "Unverified. No short replay log tied to the original binary"),
        ([(27, 1)], "scripts/stop_report.py p8",
         "Raw log naming convention"),
        ([(27, 2)], "p8 p03 p03_vendor",
         "Task marked done, vendor mismatch still unresolved"),
        ([(27, 4)], "",
         "Unverified. Task ledger says this report but does not record the reason for the placeholder"),
        ([(154, 2), (155, 2), (156, 2)], "",
         "Unverified. Hypothesis without an isolated comparison or attribution"),
        ([(160, 1), (160, 2)], "",
         "Unverified. Missing historical chronology or handoff record"),
        ([(160, 3)], "fhe/r1.cpp qk4060",
         "Projection divisor and bias scaling, client restores squared factor before normalization"),
        ([(160, 4), (185, 2)], "qk4060",
         "Rows 1 and 3 failed unscaled, rows 2 and 4 passed scaled. The quoted scaled error is row 4"),
        ([(160, 5), (195, 1), (195, 2), (195, 3), (195, 4), (195, 5), (195, 6)], "",
         "Unverified. Open question or missing measurement, no conclusion established"),
        ([(162, 1), (162, 3), (163, 7), (179, 2)], "",
         "Unverified. Interpretation or scope qualification, not a measured result"),
        ([(162, 2)], "fhe/r1.cpp p4_2",
         "Integrated context and tiled feed-forward path"),
        ([(163, 1), (163, 2)], "",
         "Unverified. No synchronized workload timeline to establish overlap or isolation"),
        ([(163, 3)], "fhe/r1.cpp",
         "cudaMemGetInfo samples total device usage without process attribution"),
        ([(163, 4)], "fhe/r1.cpp p4_3_single_1797900809211028800",
         "Native getrusage high-water marks do not attribute retained memory"),
        ([(163, 5)], "fhe/r1.cpp p4_4",
         "Elapsed intervals measured by native timers"),
        ([(163, 6)], "p4_3",
         "Distinct gpu_clock_mhz readings"),
        ([(165, 2)], "p5_ln p5_ranges fhe/ln_probe.cpp model/ln_reference.py",
         "Index 203 output LayerNorm has zero outside tokens, balanced recurrence and local refresh"),
        ([(165, 3)], "",
         "Unverified. Probe log confirms dnum 4 but does not document the approval history"),
        ([(165, 4), (165, 5)], "p5_ln eval/cost_model.py",
         "Both records retained, model filters for dnum 3"),
        ([(165, 6)], "t1_9 t1_8 eval/cost_model.py",
         "Model reads historical rows directly"),
        ([(166, 1), (166, 2), (166, 3)], "",
         "Unverified. No complete historical change or dependency audit"),
        ([(166, 4)], "model/pipeline.py",
         "NumPy default_rng selects the validation sample"),
        ([(166, 5)], "scripts/stop_report.py Makefile",
         "Measured tables use the raw row loader"),
        ([(166, 6)], "docs/related_work.md p8 docs/SPEC.md",
         "Separate literature, task and design records"),
        ([(166, 7), (191, 1), (191, 2)], "",
         "Unverified. Historical funding or release decision without a decision record"),
        ([(179, 1), (179, 3)], "p7_3",
         "Scan records five pattern categories, limited to the recorded archive"),
        ([(179, 4), (189, 1), (199, 1), (200, 1), (201, 1), (202, 1), (203, 1)], "",
         "Unverified. Recommendation or pending decision, no completed result asserted"),
        ([(185, 1)], "docs/BLOCKERS.md",
         "Historical account corroborated by both local t3_2.jsonl records. The log itself is untracked"),
        ([(185, 3), (185, 4), (185, 5), (185, 6)], "docs/BLOCKERS.md",
         "Contemporaneous incident account only, no independent console transcript"),
        ([(185, 7)], "docs/BLOCKERS.md p4_3 model/pipeline.py",
         "Ordered split completed across multiple sessions"),
        ([(185, 8)], "",
         "Unverified. Historical abort documented, recurrence risk not quantified"),
    ],
    "RESULTS_RETURN_2.md": [
        ([(16, 2)], "docs/BLOCKERS.md p12",
         "Recorded stop at P12, scoped to that report"),
        ([(20, 1)], "scripts/return2.py p12_tasks",
         "Raw log naming convention"),
        ([(20, 2)], "p12 p12_tasks scripts/return2.py",
         "Vendor reproduction records an expected nonzero exit"),
        ([(44, 6), (113, 6), (199, 3)], "",
         "Unverified. Interpretation or scope qualification, not a measured result"),
        ([(50, 6)], "third_party/FIDESlib/api/CryptoContext.cpp",
         "LoadContext signature accepts a public key"),
        ([(52, 6)], "fhe/r1.cpp docs/SPEC.md",
         "Local fork shares account privileges"),
        ([(52, 7)], "",
         "Unverified. No historical file or host activity record establishes this negative claim"),
        ([(111, 2)], "p10_base p11_profile fhe/r1.cpp",
         "Base layout with extra per-round timing fields"),
        ([(111, 3)], "p10_compact fhe/r1.cpp",
         "Compact requests two output limbs"),
        ([(111, 4)], "p10_minimum fhe/r1.cpp",
         "Minimum requests one output limb"),
        ([(111, 5)], "p10_packed fhe/r1.cpp",
         "Packed head rotation by ROWS and addition into padded lanes"),
        ([(111, 6)], "p10_both fhe/r1.cpp",
         "Both flags enabled with a one-limb target"),
        ([(111, 7)], "",
         "Unverified. Logged settings cover only part of the claim, no complete before-and-after configuration"),
        ([(111, 8)], "fhe/r1.cpp model/pipeline.py",
         "Encoder timer wraps exchanges after setup and outside embedding and classifier"),
        ([(113, 1)], "third_party/FIDESlib/deps/openfhe-src/src/pke/include/cryptocontext.h fhe/r1.cpp p10_compact",
         "Compress lines 2740-2757 describe scale reduction then limb dropping, not seeded serialization"),
        ([(113, 2)], "",
         "Unverified. Only for_download calls Compress in fhe/r1.cpp. A distinct second implementation is unclear"),
        ([(113, 3)], "fhe/r1.cpp third_party/FIDESlib/api/Serialize.cpp",
         "Host materialization in the download and serialization paths"),
        ([(113, 4)], "third_party/FIDESlib/api/Serialize.hpp",
         "SerType enum lists BINARY and JSON"),
        ([(197, 2), (198, 2), (199, 2)], "",
         "Unverified. Hypothesis without an isolated comparison or attribution"),
        ([(198, 3)], "fhe/r1.cpp p4_3_single_1797900809211028800",
         "Native getrusage high-water marks do not attribute retained memory"),
        ([(203, 1), (203, 2), (203, 3), (203, 4)], "fhe/r1.cpp qk4060",
         "Projection divisor and bias scaling, client restores squared factor before normalization"),
        ([(203, 5), (203, 6), (203, 7)], "qk4060",
         "Rows 1 and 3 failed unscaled, rows 2 and 4 passed scaled. The quoted scaled error is row 4"),
        ([(205, 5)], "",
         "Unverified. No complete historical change or dependency audit"),
        ([(209, 1)], "docs/BLOCKERS.md",
         "Contemporaneous incident account only, no independent console transcript"),
        ([(209, 2)], "",
         "Unverified. Single-worker run completed with synchronization, but no controlled test isolates what prevented recurrence"),
        ([(209, 3)], "",
         "Unverified. No short replay log tied to the original binary"),
        ([(211, 6)], "",
         "Unverified. Stop recorded after P12, exact timing not established"),
        ([(215, 2)], "docs/DELTA_OPTIONS.md",
         "Document link checked"),
        ([(216, 1), (217, 2), (225, 1), (226, 1), (227, 1), (228, 1)], "",
         "Unverified. Recommendation or pending decision, no completed result asserted"),
        ([(216, 2)], "model/pipeline.py fhe/r1.cpp",
         "Base mode remains selectable"),
        ([(217, 1)], "",
         "Unverified. Historical funding or release decision without a decision record"),
        ([(221, 1)], "",
         "Unverified. Open question or missing measurement, no conclusion established"),
    ],
    "RESULTS_RETURN_3.md": [
        ([(16, 2)], "p16 scripts/ffn_fit.py",
         "Sampled up designs only. Rank 128 of 128 with known bias versus 128 of 129 with fitted intercept"),
        ([(17, 1)], "p15_foldfull scripts/return3.py",
         "Per-round timings, bytes and memory in the full log"),
        ([(17, 2)], "scripts/return3.py eval/cost_model.py",
         "Link delays are calculations"),
        ([(17, 3)], "Makefile p23",
         "Archived v0.1 table reproduction with templates"),
        ([(21, 1)], "scripts/return3.py p17_tasks",
         "Raw log naming convention"),
        ([(21, 2)], "",
         "Unverified. Task ledger says this report but does not record the reason for the placeholder"),
        ([(60, 8)], "p11_profile p13_fold fhe/r1.cpp",
         "Shared rotation key generation and equal setup_rot sizes"),
        ([(89, 1), (89, 4)], "third_party/FIDESlib/api/Serialize.cpp",
         "Binary cereal serialization includes the embedded context"),
        ([(89, 2), (89, 3)], "p14_direct fhe/r1.cpp",
         "Direct client and wrapper server exchanged ciphertexts in both directions"),
        ([(89, 5), (89, 6), (89, 7)], "p10_base p10_minimum p13_fold p14_direct scripts/return3.py fhe/r1.cpp",
         "Per-object file bytes minus polynomial payload, grouped by limb count"),
        ([(205, 2)], "",
         "Unverified. Unsupported causal attribution. Combined changes were measured without isolating individual effects"),
        ([(206, 2), (207, 2)], "",
         "Unverified. Hypothesis without an isolated comparison or attribution"),
        ([(206, 3)], "fhe/r1.cpp",
         "cudaMemGetInfo samples total device usage without process attribution"),
        ([(211, 1)], "",
         "Unverified. No synchronized workload timeline to establish overlap or isolation"),
        ([(211, 2)], "p13_fold p14_direct fhe/r1.cpp",
         "Capture enabled inside timed encoder for fold and direct"),
        ([(211, 3), (211, 4)], "p15_foldfull fhe/r1.cpp model/pipeline.py",
         "Foldfull disables capture and uses one process pair in single-worker mode"),
        ([(211, 5)], "",
         "Unverified. Logged settings cover only part of the claim, no complete before-and-after configuration"),
        ([(211, 6)], "scripts/ffn_fit.py .gitignore fhe/r1.cpp",
         "Capture path under ignored build storage"),
        ([(211, 7)], "p16 scripts/return3.py",
         "Tables read the summary records"),
        ([(211, 8)], "",
         "Unverified. No complete historical change or dependency audit"),
        ([(215, 1)], "",
         "Unverified. Completed logs pass but cannot exclude failures in unlogged attempts"),
        ([(215, 2)], "p03_vendor p12 docs/BLOCKERS.md",
         "Vendor test and assertion recorded separately from inference"),
        ([(215, 4)], "",
         "Unverified. Single-worker run completed with synchronization, but no controlled test isolates what prevented recurrence"),
        ([(215, 5)], "docs/BLOCKERS.md",
         "Document link checked"),
        ([(219, 1), (228, 1), (230, 1)], "",
         "Unverified. Recommendation or pending decision, no completed result asserted"),
        ([(220, 2)], "",
         "Unverified. Historical funding or release decision without a decision record"),
        ([(224, 1)], "",
         "Unverified. Open question or missing measurement, no conclusion established"),
    ],
    "RESULTS_RETURN_4.md": [
        ([(16, 1), (120, 1), (120, 2), (155, 1)], "",
         "Unverified. Missing Nsight diagnostics. CUPTI summaries alone cannot establish the export failure"),
        ([(69, 1), (69, 2)], "fhe/p18_build.py third_party/FIDESlib/src/CKKS/LimbPartitionMGPU.cu",
         "Non-graph asynchronous free replaces a commented release"),
        ([(69, 3), (69, 4)], "fhe/p18_build.py third_party/FIDESlib/src/CudaUtils.cu",
         "Duplicate event creation and patched slab selection"),
        ([(69, 5)], "fhe/p18_build.py model/pipeline.py p18_mem872",
         "Combined patch build, individual effects unmeasured"),
        ([(69, 7)], "",
         "Unverified. No historical file or host activity record establishes this negative claim"),
        ([(90, 1)], "third_party/FIDESlib/deps/openfhe-src/src/pke/include/cryptocontext.h third_party/FIDESlib/api/CryptoContext.cpp",
         "Private-key overloads verified at OpenFHE lines 1419 and 1445 and FIDESlib lines 644 and 664"),
        ([(90, 2)], "",
         "Unverified. No record of the scope of the historical source inspection"),
        ([(90, 4)], "third_party/FIDESlib/api/Serialize.hpp",
         "SerType enum lists BINARY and JSON"),
        ([(90, 5)], "third_party/FIDESlib/deps/openfhe-src/src/pke/include/cryptocontext.h fhe/r1.cpp p10_compact",
         "Compress lines 2740-2757 describe scale reduction then limb dropping, not seeded serialization"),
        ([(120, 3)], "fhe/r1.cpp p21",
         "Concurrent kernel callback records names and duration, summary includes calls"),
        ([(120, 4)], "",
         "Unverified. Timing summary lacks bandwidth fields, original profiler configuration unavailable"),
        ([(120, 6)], "p21 fhe/r1.cpp",
         "Recomputed local kernels21.tsv by symbol. All 16 call counts and summed durations matched, trace freshness not independently attested"),
        ([(146, 1)], "",
         "Unverified. Unsupported causal attribution. Combined changes were measured without isolating individual effects"),
        ([(147, 1)], "",
         "Unverified. Hypothesis without an isolated comparison or attribution"),
        ([(151, 1)], "",
         "Unverified. Session boundary at 793 is recorded, interruption cause is unconfirmed"),
        ([(151, 2)], "p18_mem872 model/pipeline.py fhe/r1.cpp",
         "Session starts at 0 and 793, prefix validation and per-session KeyGen in code"),
        ([(151, 3)], "",
         "Unverified. No synchronized workload timeline to establish overlap or isolation"),
        ([(151, 4)], "p19_memory scripts/return5.py",
         "Full ordered split with one process pair"),
        ([(151, 5)], "",
         "Unverified. Logged settings cover only part of the claim, no complete before-and-after configuration"),
        ([(151, 6)], "p19_upload p19_memory docs/SPEC.md scripts/return5.py",
         "Paired predictions verified on fixed sample and full split"),
        ([(151, 7)], "",
         "Unverified. Completed logs pass but cannot exclude failures in unlogged attempts"),
        ([(155, 3)], "docs/BLOCKERS.md",
         "Document link checked"),
        ([(155, 5), (155, 6)], "model/pipeline.py",
         "run_session selects default or isolated binary by mode"),
        ([(155, 7)], "Makefile p23",
         "Archived v0.1 table reproduction with templates"),
        ([(159, 1), (167, 1), (168, 1)], "",
         "Unverified. Recommendation or pending decision, no completed result asserted"),
        ([(159, 2)], "",
         "Unverified. Historical funding or release decision without a decision record"),
        ([(163, 1)], "",
         "Unverified. Open question or missing measurement, no conclusion established"),
    ],
    "RESULTS_RETURN_5.md": [
        ([(9, 1)], "p19_upload p19_memory docs/SPEC.md scripts/return5.py",
         "Paired predictions verified on fixed sample and full split"),
        ([(9, 2)], "p19_memory results/raw/p24.csv fhe/r1.cpp",
         "Device and pool readings do not provide complete process VRAM"),
        ([(9, 3)], "scripts/return5.py docs/SPEC.md",
         "Conditional network calculations only"),
        ([(9, 4), (29, 1), (29, 3), (29, 4), (29, 5)], "p23 Makefile",
         "Archived v0.1 checksum test records five matching outputs and requires templates"),
        ([(29, 6), (112, 7)], "p6_2 docs/related_work.md scripts/return5.py",
         "Comparison combines raw rows with the literature ledger"),
        ([(31, 3), (31, 4), (31, 5)], "fhe/p18_build.py third_party/FIDESlib/src/CudaUtils.cu",
         "Patched slab selection followed by small-request override and free-list check"),
        ([(37, 2), (112, 8)], "",
         "Unverified. No historical file or host activity record establishes this negative claim"),
        ([(108, 1)], "",
         "Unverified. Hypothesis without an isolated comparison or attribution"),
        ([(108, 2)], "",
         "Unverified. Device and pool samples lack process attribution, no exhaustive owner trace"),
        ([(112, 1)], "p19_memory p24 model/pipeline.py",
         "Replay covers indices 0 through 39 including historical peak index 26"),
        ([(112, 2), (112, 3)], "results/raw/p24_idle.txt scripts/return5.py",
         "One launch snapshot cannot prove continuous exclusivity"),
        ([(112, 4)], "",
         "Unverified. Logged settings cover only part of the claim, no complete before-and-after configuration"),
        ([(112, 5)], "scripts/return5.py model/pipeline.py fhe/r1.cpp",
         "Local sum includes embedding, encoder and classifier only"),
        ([(112, 6)], "",
         "Unverified. No complete prior-version comparison of all variant records"),
        ([(120, 1)], "",
         "Unverified. Recommendation or pending decision, no completed result asserted"),
        ([(120, 2)], "",
         "Unverified. Historical funding or release decision without a decision record"),
        ([(124, 1)], "",
         "Unverified. Open question or missing measurement, no conclusion established"),
    ],
    "RESULTS_RETURN_6.md": [
        ([(5, 1)], "fhe/r1.cpp",
         "Baseline checked at a65e012 before b951d04, make_baby calls EvalRotate in a loop"),
        ([(5, 2)], "",
         "Unverified. Batched calls visible in b951d04, earlier uncommitted working tree not archived"),
        ([(5, 3), (5, 4)], "fhe/r1.cpp model/pipeline.py",
         "Checked at b951d04 and current source. Both call sites share make_baby and only explicit hoist mode enables batching"),
        ([(18, 1)], "",
         "Unverified. No dated work log establishes when later milestones started"),
    ],
}

reviews = {}
for document, groups in review_groups.items():
    for positions, citations, note in groups:
        for line_number, sentence_number in positions:
            key = (document, line_number, sentence_number)
            if key in reviews:
                raise ValueError(f"Duplicate source review: {key}")
            reviews[key] = (citations, note)


def audit(path):
    if path.name in pins and hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=pins[path.name]:
        raise ValueError(f"Recheck citations after edits to {path}")
    code=False
    table=False
    section=""
    for no,raw in enumerate(path.read_text(encoding="utf8").splitlines(),1):
        line=raw.strip()
        if line.startswith("```"):
            code=not code
            continue
        if not line:
            table=False
        if code or not line or line.startswith(("<!--","![")):
            continue
        if line.startswith("#"):
            section=line
            continue
        tab=line.startswith("|")
        header=tab and not table
        if header:
            table_start=no
        table=tab
        if header or re.fullmatch(r"[ |:\-]+",line):
            continue
        if path.name=="RESULTS_RETURN_7.md" and section.startswith(("## P31","## P32")):
            break
        evidence=sources[path.name].get(no,"")
        if line.startswith(">"):
            evidence=p19
        if tab:
            evidence=tables.get(path.name,{}).get(table_start,"")
            log=line.split("|")[1].strip()
            if re.fullmatch(r"p\d+_\w+",log) and Path(f"results/raw/{log}.jsonl").is_file():
                evidence=log
            if evidence and path.name.startswith("RESULTS_RETURN_"):
                generator="scripts/return"+path.stem.rsplit("_",1)[1]+".py"
                if generator not in evidence:
                    evidence+=" "+generator
            if path.name=="RESULTS_RETURN_7.md":
                evidence=p28+" fhe/r1.cpp" if "P30" not in section else p19+" scripts/return7.py"
            if path.name=="RESULTS_RETURN_6.md":
                evidence="docs/BLOCKERS.md scripts/return6.py"
        if path.name=="RESULTS_RETURN_7.md" and section.startswith("## P30"):
            evidence=p19+" scripts/return7.py"
        if path.name=="RESULTS_RETURN_7.md" and section.startswith("## P29"):
            evidence="docs/BLOCKERS.md scripts/install.sh p29 p29_replay model/pipeline.py"
        line=re.sub(r"^(?:>\s*|- |\d+\. )","",line)
        # Keep code spans intact, including commands with spaces.
        spans=[]
        def protect(m):
            spans.append(m[0])
            return f"@@{len(spans)-1}@@"
        safe=re.sub(r"`[^`]*`",protect,line)
        for ordinal, piece in enumerate([safe] if tab else re.split(r"(?<=[.?!])\s+(?=\S)",safe), 1):
            sentence=re.sub(r"@@(\d+)@@",lambda m:spans[int(m[1])],piece)
            ev=evidence
            if re.search(r"unverified|unknown|hypothes|possible|unconfirmed|unavailable|no user application|forced|only in|earlier binary|unresolved|identical accuracy|original binary|crash was avoided|server OpenMP|below-64|MEMPOOL|GPUmalloc|G5|observed Windows|FIDESlib api|No new|succeeded unchanged|stopped there|remains local|remain local|Nsight|shared OS|by a script|private working|pending human",sentence,re.I):
                ev=""
            if sentence.startswith("The vendor NTT"):
                ev="p03_vendor"
            if sentence=="FIDESlib is MIT.":
                ev="third_party/FIDESlib/LICENSE.txt"
            if path.name=="RESULTS_RETURN_6.md" and no==5:
                ev=""  # The historical working tree was never archived.
            if sentence.startswith("No server-only inference"):
                ev="docs/SPEC.md"
            if "retained WSL journal" in sentence:
                ev="docs/BLOCKERS.md"
            if path.name=="RESULTS_RETURN_7.md" and no in (28,29,30,31,33):
                vendor="third_party/FIDESlib/"
                ev="fhe/r1.cpp scripts/return6.py scripts/install.sh"
                if Path(vendor+"src/CKKS/Ciphertext.cpp").exists():
                    ev+=" "+vendor+"api/CryptoContext.cpp "+vendor+"src/CKKS/Ciphertext.cpp"
                else:
                    ev=""
            tags=[]
            if path.name=="RESULTS_RETURN_4.md" and no==101 and sentence.startswith(("All four runs", "Plaintext logits", "Hybrid logits")):
                ev="p10_base p10_both p13_fold p19_upload scripts/return7.py"
            if path.name=="README.md" and sentence.startswith("CipherLM is available under"):
                ev="LICENSE"
            if "Experiments stopped" in sentence or "cause remains unexplained" in sentence:
                ev=""
            if "vendor NTT failure" in sentence:
                ev="p03_vendor docs/BLOCKERS.md"
            if sentence.startswith("The NumPy packing check"):
                ev="tests/test_heads.py"
            if re.search(r"speed[ -]?up",sentence,re.I):
                tags.append("speedup disclaimer" if re.search(r"\bno\b",sentence,re.I) else "check speedup")
            if re.search(r"\bfirst\b",sentence,re.I):
                tags.append("first: order, no novelty claim")
            if re.search(r"\b8\s*Gi?B\b|8187\.5|fits? (?:in|on) .*memory",sentence,re.I):
                tags.append("capacity: device sample cannot establish 8 GB fit")
            review = reviews.get((path.name, no, ordinal))
            if review:
                ev, note = review
                missing = [p for p in ev.split() if p.startswith("third_party/") and not Path(p).is_file()]
                if missing:
                    ev = ""
                    note = "Unverified: missing vendor source " + ", ".join(missing)
                tags.append(note)
            elif not ev:
                if tab:
                    tags.append("historical table row: check revision and linked record")
                elif re.search(r"unknown|unverified|unresolved|unconfirmed|unexplained|hypothes|possible|unavailable",sentence,re.I):
                    tags.append("explicit uncertainty")
                elif re.match(r"Run |Use |Select |Capture |Pin |Check |Install |Build |Rebuild |Repeat |Verify |Record ",sentence):
                    tags.append("instruction or proposed work")
                else:
                    tags.append("needs source review")
            paths=[key if "/" in key or key in ('Makefile','LICENSE','.gitignore') else "results/raw/"+key+".jsonl" for key in ev.split()]
            assert all(Path(k).is_file() for k in paths),paths
            yield [path.as_posix(),no,sentence,"SUPPORTED" if paths else "UNVERIFIED"," | ".join(paths)," / ".join(tags)]

if __name__=="__main__":
    inputs=[Path("README.md"),*sorted(Path("docs").glob("RESULTS_RETURN*.md")),Path("docs/paper/CAPTIONS.md")]
    records=[r for path in inputs for r in audit(path)]
    with Path("docs/claims.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["file","line","sentence_or_table_row","status","evidence","review"])
        out.writerows(records)
    print(Counter(r[3] for r in records))
