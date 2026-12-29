"""Sentence inventory for the P31 snapshot. Recheck evidence on source edits."""
from pathlib import Path
import csv
import hashlib
import re
from collections import Counter

# Evidence is scoped to the source lines reviewed. Historical status and
# commit IDs without a corresponding artifact remain unverified.
p19 = "p19_memory scripts/return5.py"
p28 = "p28_hoist p28_scalar p19_upload scripts/return7.py"
pins = {
    "README.md": "c4ab69e9a923b9167d35850d9dcaf98e90283a7818db38fc5e9ec9fef650173d",
    "RESULTS_RETURN.md": "0488244009f0828ffaed3569b00447c72555319d1d941bf6668f97afb198e59e",
    "RESULTS_RETURN_2.md": "77ceb14f59b0bd638b15c5d90601deae94f7cfadecb19c80476b7b58f2e74269",
    "RESULTS_RETURN_3.md": "bec98de831db32098604d83fac349dfa88997281403958dee80644650b89808a",
    "RESULTS_RETURN_4.md": "a445947fb0c5e99374de811854683f115881e72932da740bec807cb18c2ce332",
    "RESULTS_RETURN_5.md": "72e5595340bd5bd335b40c41a74b86657511241df5e0a6d63cd3bdd50b924ac2",
    "RESULTS_RETURN_6.md": "6de665b70f7dbac324118b7828737c1b8303d6dcf7b3a96c771743071e05abd6",
    "CAPTIONS.md": "cc723c12d7f5e816ca5afc8d4a1fe61e05a072c68fd019fa27c1723cf8f9605a",
}

# Positions in the pinned documents are one-based. A table citation is
# attached to its header, never to the surrounding prose.
def load_sources(path):
    lines, tables, reviews = {}, {}, {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            doc, kind = row["document"], row["kind"]
            line = int(row["line"])
            if kind == "sentence":
                key = (doc, line, int(row["sentence"]))
                target, value = reviews, (row["sources"], row["review"])
            else:
                target = {"line": lines, "table": tables}[kind]
                key, value = (doc, line), row["sources"]
            if key in target:
                raise ValueError(f"Duplicate {kind} citation: {key}")
            target[key] = value
    return lines, tables, reviews


sources, tables, reviews = load_sources(Path(__file__).with_name("claim_sources.csv"))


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
        evidence=sources.get((path.name, no), "")
        if line.startswith(">"):
            evidence=p19
        if tab:
            evidence=tables.get((path.name, table_start), "")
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
