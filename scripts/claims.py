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
        for piece in ([safe] if tab else re.split(r"(?<=[.?!])\s+(?=\S)",safe)):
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
            if not ev:
                if tab:
                    tags.append("historical table row: check revision and linked record")
                elif re.search(r"unknown|unverified|unresolved|unconfirmed|unexplained|hypothes|possible|unavailable",sentence,re.I):
                    tags.append("explicit uncertainty")
                elif re.match(r"Run |Use |Select |Capture |Pin |Check |Install |Build |Rebuild |Repeat |Verify |Record ",sentence):
                    tags.append("instruction or proposed work")
                else:
                    tags.append("needs source review")
            paths=[key if "/" in key or key in ('Makefile','LICENSE') else "results/raw/"+key+".jsonl" for key in ev.split()]
            assert all(Path(k).is_file() for k in paths),paths
            yield [path.as_posix(),no,sentence,"SUPPORTED" if paths else "UNVERIFIED"," | ".join(paths)," / ".join(tags)]

if __name__=="__main__":
    inputs=[Path("README.md"),*sorted(Path("docs").glob("RESULTS_RETURN*.md")),Path("docs/paper/CAPTIONS.md")]
    records=[r for path in inputs for r in audit(path)]
    with Path("docs/claims.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["file","line","sentence_or_table_row","status","evidence","review"])
        out.writerows(records)
    print(Counter(r[3] for r in records),Counter(r[5] for r in records))
