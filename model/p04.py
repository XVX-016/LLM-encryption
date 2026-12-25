from pathlib import Path
import torch
import numpy as np
from transformers import BertTokenizer, BertConfig, BertModel
from huggingface_hub import hf_hub_download
from datasets import load_dataset
from t3_1_reference import bsgs_matmul

name = "prajjwal1/bert-tiny"
tok = BertTokenizer.from_pretrained(name)
model = BertModel(BertConfig.from_json_file(hf_hub_download(name, "config.json"))).eval()
sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
model.load_state_dict({k[5:].replace(".gamma",".weight").replace(".beta",".bias"): v
                       for k,v in sd.items() if k.startswith("bert.") and k != "bert.embeddings.position_ids"})
dev = load_dataset("nyu-mll/glue", "sst2", split="validation")
batch = tok(dev[0]["sentence"], padding="max_length", truncation=True, max_length=32, return_tensors="pt")
with torch.no_grad():
    x = model.embeddings(batch["input_ids"])[0].double().numpy()
    w = model.encoder.layer[0].attention.self.query.weight.T.double().numpy()
np.testing.assert_allclose(bsgs_matmul(x,w), x@w, atol=1e-10, rtol=0)
out = Path("fhe/build/p04")
out.mkdir(exist_ok=True)
for key, value in dict(x=x,w=w,y_ref=x@w).items():
    value.tofile(out / (key+".bin"))
print("PASS", x.shape)

