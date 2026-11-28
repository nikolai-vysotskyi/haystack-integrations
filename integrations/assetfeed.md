---
# SPDX-License-Identifier: CC0-1.0
layout: integration
name: AssetFeed
description: Use AssetFeed embedding and OCR models in Haystack via its OpenAI-compatible API, plus reranking, AI text detection and finance post classification over REST
authors:
    - name: AssetFeed
      socials:
        github: assetfeed
pypi: https://pypi.org/project/haystack-ai/
repo: https://github.com/assetfeed/assetfeed-mcp
type: Model Provider
report_issue: https://github.com/assetfeed/assetfeed-mcp/issues
logo: /logos/assetfeed.png
version: Haystack 2.0
toc: true
---

### **Table of Contents**

- [Overview](#overview)
- [Setup](#setup)
- [Usage](#usage)
- [REST endpoints without a Haystack component](#rest-endpoints-without-a-haystack-component)

## Overview

[AssetFeed](https://assetfeed.com/) provides models through one API: text embeddings, image-to-text (OCR), reranking, an AI text detector and a classifier for finance posts.
Embeddings and OCR use the OpenAI format, so Haystack's OpenAI components work with them by setting `api_base_url`.
Reranking, the detector and the classifier have their own REST endpoints, shown at the end of this page.

| Model | What it does | Model page |
|---|---|---|
| `assetfeed/assetfeed-embed-v1` | Text embeddings with 1024, 512 or 256 dimensions | [Embeddings](https://assetfeed.com/models/embeddings) |
| `assetfeed/assetfeed-ocr-v1` | Returns the text found in images | [OCR](https://assetfeed.com/models/ocr) |
| `assetfeed/assetfeed-rerank-v1` | Scores documents against a query | [Reranker](https://assetfeed.com/models/reranker) |

The AI detector is documented on the [AI content detector API page](https://assetfeed.com/ai-content-detector/api), and the classifier on the [classifier page](https://assetfeed.com/models/classifier). The full model list is at [assetfeed.com/models](https://assetfeed.com/models).

## Setup

1. Create an API key at [assetfeed.com/api-keys](https://assetfeed.com/api-keys). Pricing is on the [pricing page](https://assetfeed.com/pricing).
2. Set the key as an environment variable:

    ```bash
    export ASSETFEED_API_KEY=<your-api-key>
    ```

3. Install Haystack:

    ```bash
    pip install haystack-ai
    ```

The OpenAI-compatible base URL is `https://api.assetfeed.com/api/v1/models`.
Requests send the key as `Authorization: Bearer <key>`.

## Usage

### Embeddings with `OpenAIDocumentEmbedder` and `OpenAITextEmbedder`

`assetfeed/assetfeed-embed-v1` supports 1024, 512 and 256 dimensions. The examples use `dimensions=512`.
One request takes up to 64 inputs; queries are truncated at 512 tokens and documents at 1024 tokens.

```python
from haystack import Document, Pipeline
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.utils import Secret

ASSETFEED_URL = "https://api.assetfeed.com/api/v1/models"
API_KEY = Secret.from_env_var("ASSETFEED_API_KEY")
MODEL = "assetfeed/assetfeed-embed-v1"

document_store = InMemoryDocumentStore()
document_embedder = OpenAIDocumentEmbedder(
    api_key=API_KEY, api_base_url=ASSETFEED_URL, model=MODEL, dimensions=512
)
documents = [
    Document(content="Employees may work remotely for up to three days per week."),
    Document(content="Travel expenses must be submitted within 30 days."),
    Document(content="The office is closed on public holidays in Berlin."),
]
document_store.write_documents(document_embedder.run(documents)["documents"])

query_pipeline = Pipeline()
query_pipeline.add_component(
    "text_embedder",
    OpenAITextEmbedder(api_key=API_KEY, api_base_url=ASSETFEED_URL, model=MODEL, dimensions=512),
)
query_pipeline.add_component(
    "retriever", InMemoryEmbeddingRetriever(document_store=document_store, top_k=2)
)
query_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")

result = query_pipeline.run({"text_embedder": {"text": "How many days can I work from home?"}})
for document in result["retriever"]["documents"]:
    print(document.content)
```

Use the same `dimensions` value for documents and queries.

### OCR with `OpenAIChatGenerator`

`assetfeed/assetfeed-ocr-v1` is called through the chat completions endpoint.
The message holds only the image, and the reply is the text found in it.
A request takes up to 8 images of up to 15 MB each, in PNG, JPEG, WebP or GIF format. Streaming is not supported.

```python
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage, ImageContent
from haystack.utils import Secret

generator = OpenAIChatGenerator(
    api_key=Secret.from_env_var("ASSETFEED_API_KEY"),
    api_base_url="https://api.assetfeed.com/api/v1/models",
    model="assetfeed/assetfeed-ocr-v1",
)

image = ImageContent.from_file_path("screenshot.png")
message = ChatMessage.from_user(content_parts=[image])
response = generator.run(messages=[message])
print(response["replies"][0].text)
```

To read an image from a web address, use `ImageContent.from_url("https://example.com/post.png")` instead of `from_file_path`.

## REST endpoints without a Haystack component

These endpoints use the same API key. Replace the `requests` calls with your own client if you prefer.

### Reranking

`POST https://api.assetfeed.com/api/v1/models/rerank` takes a `query` and up to 100 `documents` and returns a relevance score per document.
Each document is truncated at 4096 tokens. Details are on the [reranker API page](https://assetfeed.com/models/reranker/api).

```python
import os

import requests

response = requests.post(
    "https://api.assetfeed.com/api/v1/models/rerank",
    headers={"Authorization": f"Bearer {os.environ['ASSETFEED_API_KEY']}"},
    json={
        "model": "assetfeed/assetfeed-rerank-v1",
        "query": "How many days can I work from home?",
        "documents": [
            "Employees may work remotely for up to three days per week.",
            "Travel expenses must be submitted within 30 days.",
        ],
        "top_n": 2,
    },
    timeout=60,
)
response.raise_for_status()
for item in response.json()["results"]:
    print(item["index"], item["relevance_score"])
```

`index` is the position of the document in the `documents` list.

### AI text detector

`POST https://api.assetfeed.com/api/v1/ai-detector/checks` estimates how much of an English text reads as AI-written.
The text needs at least 50 words. The result is a probabilistic estimate, not proof, and checks made with an API key are not stored.
See the [detector API page](https://assetfeed.com/ai-content-detector/api).

```python
import os

import requests

text = open("draft.txt", encoding="utf-8").read()
response = requests.post(
    "https://api.assetfeed.com/api/v1/ai-detector/checks",
    headers={"Authorization": f"Bearer {os.environ['ASSETFEED_API_KEY']}"},
    json={"text": text},
    timeout=60,
)
response.raise_for_status()
result = response.json()
print(result["ai_fraction"], result["verdict"])
```

### Finance post classifier

`POST https://api.assetfeed.com/api/v1/classifier/classify` takes a post as multipart form data, with `text` (up to 6000 characters) and/or up to 4 `images[]` of up to 8 MB each.
It returns the content type, promo type, asset classes, event type, direction and entities, plus the OCR text of each image.
The limit is 20 requests per minute. See the [classifier API page](https://assetfeed.com/models/classifier/api).

```python
import os

import requests

response = requests.post(
    "https://api.assetfeed.com/api/v1/classifier/classify",
    headers={"Authorization": f"Bearer {os.environ['ASSETFEED_API_KEY']}"},
    files={"text": (None, "BTC breaks above 100k, ETF inflows hit a weekly high.")},
    timeout=60,
)
response.raise_for_status()
print(response.json())
```

### MCP

AssetFeed also runs a remote MCP server at `https://api.assetfeed.com/mcp` with market data and the AI detector, and a detector-only endpoint at `https://api.assetfeed.com/mcp/ai-detection`. See [assetfeed.com/mcp](https://assetfeed.com/mcp) and [assetfeed.com/ai-content-detector/mcp](https://assetfeed.com/ai-content-detector/mcp).
