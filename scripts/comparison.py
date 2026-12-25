"""Snapshot selected figures verbatim from the reviewed literature ledger."""
from pathlib import Path
import json

table = [line.split("|") for line in Path("docs/related_work.md").read_text(encoding="utf8").splitlines()
         if line.startswith("| ")][1:14]  # frozen P6 ledger, before P22 additions
# Each pair delimits a single reported result, omitting unrelated configurations.
cuts = [("HMult "," (Table"),("0."," on"),("decode "," (Abstract"),("decode "," (512"),
        ("5.","token,"),("BERT-Tiny ","),"),None,("273."," on"),None,None,
        ("Safhire 8-bit "," (l="),None,("400."," (")]
names = ["FIDESlib","Cheddar","Sylph","Perseus","Private and Verifiable Outsourcing",
         "POLARIS","Phantom","Terrazzo","KeyMemRT","BXT","Safhire","THE-X","THEMIS"]
work = ["CKKS primitive","ResNet-20","Llama-3-8B","Llama-3-8B","Llama 2-70B","BERT-Tiny",
        "GPU CKKS","BERT-base","memory study","Logistic Regression and CNN","ResNet-20, assumed network",
        "BERT-tiny","BERT-base"]
assert len(table)==len(cuts)==len(names)==len(work)
records=[]
for row,name,w,cut in zip(table,names,work,cuts):
    assert name in row[1] and len(row)==9
    latency = "unknown here"
    if cut:
        text = row[5].strip()
        start = text.index(cut[0])
        stop = text.index(cut[1],start)
        latency = text[start:stop]
        if name=="POLARIS":
            latency+=")"
        if name==names[4]:
            latency+="token"
    hardware = row[4].strip().split(";")[0].split(" (")[0]
    if name in ("Cheddar","Terrazzo"):
        hardware = row[5].split("RTX ")[1].split()[0]
        hardware = "RTX "+hardware
    if name=="Safhire":
        hardware=row[4].strip().split(",")[0]
        w+=", "+row[5].split("assumed ")[1].split(" network")[0]+", l=0"
    if name=="Terrazzo":
        w=row[5].split(":")[0]
    if name=="THEMIS":
        w=row[3].split(".")[0].strip()
    records.append(dict(name=name,hardware=hardware,workload=w,latency=latency,url=row[7].split()[0]))
    print(name,latency,hardware[:48])
Path("results/raw/p6_2.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
