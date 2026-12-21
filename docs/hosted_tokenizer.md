# Hosted MiniLM tokenizer check

Run this only in an eligible free hosted Jupyter notebook with temporary working storage and permitted Internet access. A CPU notebook is sufficient. Copy the project source, `pyproject.toml`, `configs/default.json`, `data/sources.json` and the original `data/synthetic/` directory to the notebook's writable project folder. Leave evaluation files and public candidates out of the upload. Run from that folder. This uses the tokenizer files only.

```python
%pip install -e . "tokenizers>=0.22,<1" huggingface_hub
```

```python
import json
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer as FastTokenizer

from repair_assistant.chunking import Tokenizer
from repair_assistant.config import load_config
from repair_assistant.ingest import build_corpus

root = Path.cwd()
model_id = "sentence-transformers/all-MiniLM-L6-v2"
revision = "c21050a7ef692090620a6d037dd736908f9c7cf6"
```

The sentence embedding configuration caps inputs at **256 tokens**. That is the applicable limit for the embedding pipeline. The separate tokenizer metadata advertises 512. Count the exact stored text including its prefix and special tokens, with truncation and padding disabled. [Sentence embedding configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/c21050a7ef692090620a6d037dd736908f9c7cf6/sentence_bert_config.json), [tokenizer metadata](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/c21050a7ef692090620a6d037dd736908f9c7cf6/tokenizer_config.json)

```python
def fetch(name):
    return hf_hub_download(model_id, name, revision=revision, token=False)

sentence_config = json.loads(Path(fetch("sentence_bert_config.json")).read_bytes())
encoder_limit = sentence_config["max_seq_length"]
assert encoder_limit == 256
assert load_config(root).chunking.max_tokens <= min(180, encoder_limit)

fast = FastTokenizer.from_file(fetch("tokenizer.json"))
fast.no_truncation()
fast.no_padding()
tokenizer = Tokenizer(
    identity=f"{model_id}@{revision}/tokenizers-{version('tokenizers')}",
    count=lambda text, special: len(fast.encode(text, add_special_tokens=special).ids),
)
manifest = build_corpus(root, tokenizer)
assert manifest["synthetic_only"]
chunks = [
    json.loads(line)
    for line in (root / "artifacts/corpus/chunks.jsonl").read_text(encoding="utf-8").splitlines()
]
assert len(chunks) == manifest["chunks"] > 0
for chunk in chunks:
    encoding = fast.encode(chunk["text"], add_special_tokens=True)
    assert not encoding.overflowing
    assert 0 < len(encoding.ids) == chunk["token_count"] <= 180

print({
    "fingerprint": manifest["fingerprint"],
    "chunks_sha256": manifest["chunks_sha256"],
    "tokenizer": manifest["settings"]["tokenizer"],
    "max_tokens_observed": max(chunk["token_count"] for chunk in chunks),
    "chunks_checked": len(chunks),
    "encoder_limit": encoder_limit,
})
```

Save the printed result with the hosted run record. Rebuild existing artifacts with the verified tokenizer before a future encoder run. Once a public manual is approved, use the exact local PDF identified by the manifest and open it in a PDF viewer. Compare text and the physical page ordinal against `inspect-evidence SOURCE_ID --page N`. Record the displayed label separately when present. Keep any restricted manual and its extracted text within the approved processing location.
