# Third-party attribution

The corpus and evaluation fixtures are original to the project. The candidate manual entries and rights decisions are documented in the [data card](data_card.md).

| Component | Use | Upstream license or terms |
| --- | --- | --- |
| Sentence Transformers all-MiniLM-L6-v2 | Embeddings | Apache-2.0. [Pinned model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) |
| Sentence Transformers ms-marco-MiniLM-L6-v2 | Cross-encoder | Apache-2.0. [Pinned model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) |
| Qwen2.5-1.5B-Instruct | Cited answer generation | Apache-2.0. [Pinned model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/8ee93c2720648b8ffbb4942ceed829eb72978c29) |
| Chroma, Transformers, Sentence Transformers and Tokenizers | Hosted retrieval and model adapters | Apache-2.0. [Chroma](https://github.com/chroma-core/chroma) · [Transformers](https://github.com/huggingface/transformers) · [Sentence Transformers](https://github.com/huggingface/sentence-transformers) · [Tokenizers](https://github.com/huggingface/tokenizers) |
| PyTorch | Hosted CPU inference | BSD-style. [Project license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| Pydantic and rank-bm25 | Contracts and lexical ranking | MIT. [Pydantic](https://github.com/pydantic/pydantic) · [rank-bm25](https://pypi.org/project/rank-bm25/0.2.2/) |
| pypdf | PDF parsing | BSD-3-Clause. [Project license](https://github.com/py-pdf/pypdf/blob/main/LICENSE) |
| Pillow and Tesseract | Optional image decoding and hosted OCR | [Pillow license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) · [Tesseract license](https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE) |
| Gradio and Spaces | Web workspace and conditional ZeroGPU runtime | Apache-2.0. [Gradio](https://pypi.org/project/gradio/6.34.0/) · [Spaces](https://pypi.org/project/spaces/0.53.0/) |
| Kaggle Notebooks | Hosted execution | [Kaggle terms](https://www.kaggle.com/terms) |

The [CPU lock](../notebooks/requirements-kaggle-cpu.lock) records direct and transitive runtime dependencies. The demo input contains project files and source fixtures. The hosted runtime installs packages and downloads model weights from their upstream distributors.

The [Space review bundle](deployment.md#exact-publication-scope) packages the four redistributable synthetic sources and one original label image. It references upstream model revisions and leaves model weights, evaluation files and index artifacts outside the archive. A project source license is a separate owner decision.
