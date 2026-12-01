---
title: "How to Fix a Wrong Fact in AI Agent Memory"
description: "Edit a wrong fact or retire an obsolete one with the Hindsight Memories API. Check the stored record before your agent uses it again."
authors: [chrislatimer]
tags: [deep-dive, agent-memory, hindsight]
date: 2026-12-01
slug: "2026/12/01/fix-wrong-fact-agent-memory-edit-invalidate"
image: /img/blog/fix-wrong-fact-agent-memory-edit-invalidate/featured.png
---

import ThemedImage from '@theme/ThemedImage';

Your agent saved a fact that a tool already works. Then you learn the tool is not installed. You store a correction. The old claim can still come back in recall, so you have to check answers that rely on it.

One developer reported that their agent saved a wrong pull request status. The wrong record stayed active after a correction. A Hindsight user also described adding a correction while the original facts could still come back in recall. [Pull request status report](https://github.com/zeroclaw-labs/zeroclaw/issues/12607) · [Hindsight issue #3509](https://github.com/vectorize-io/hindsight/issues/3509)

<!-- truncate -->

## Decide what should happen to the fact

When only you know what changed, you can correct the stored fact yourself. The Hindsight Memories API lets you edit or invalidate a raw `world` or `experience` fact by ID. If the wrong text appears in an observation, find the source fact and curate that. [Memories API](https://hindsight.vectorize.io/developer/api/memories)

<ThemedImage
  alt="Find the wrong fact by ID. Edit it if you have verified replacement text, or invalidate it to retire it from recall."
  sources={{light: "/img/blog/fix-wrong-fact-agent-memory-edit-invalidate/curation-light.svg", dark: "/img/blog/fix-wrong-fact-agent-memory-edit-invalidate/curation-dark.svg"}}
/>

| Action | What the bank keeps | What recall can return |
| --- | --- | --- |
| Edit | Updated text under the same ID. | The corrected fact. [Edit a memory](https://hindsight.vectorize.io/developer/api/memories#edit-a-memory) |
| Invalidate | An archived fact that you can restore. | Recall excludes that fact. [Invalidate a memory](https://hindsight.vectorize.io/developer/api/memories#invalidate-a-memory-reversible) |

## 1. Find the stored fact

Use the following examples with a self-hosted Hindsight v1.3.0 server. Set `HINDSIGHT_URL` to your server base URL and `BANK_ID` to the bank you want to inspect. Include your server’s authorization header if it requires one. [v1.3.0 API handler](https://github.com/vectorize-io/hindsight/blob/v1.3.0/hindsight-api-slim/hindsight_api/api/http.py#L5454-L5514)

Search for a phrase from the wrong fact. The list endpoint searches text and context for a substring, so check each match before copying its ID. [List memory units](https://hindsight.vectorize.io/developer/api/memories#list-memory-units)

```bash
BANK_URL="${HINDSIGHT_URL%/}/v1/default/banks/$BANK_ID"
curl --fail-with-body --silent --show-error --get "$BANK_URL/memories/list" \
  --data-urlencode 'state=valid' \
  --data-urlencode 'q=legacy-export'
```

## 2. Edit or invalidate the fact

Set `MEMORY_ID` to the ID you found. If you checked the replacement against the current runbook, use that text in the edit. Hindsight re-embeds the edited fact and deletes the observations built on the old version.

When auto-consolidation is on for the bank, Hindsight tries to queue a consolidation run. The run can rebuild observations from the current facts. [Memories API](https://hindsight.vectorize.io/developer/api/memories)

```bash
MEMORY_URL="$BANK_URL/memories/$MEMORY_ID"
curl --fail-with-body --silent --show-error -X PATCH "$MEMORY_URL" \
  -H 'Content-Type: application/json' \
  --data '{"text":"Run export-v2 to generate the daily report."}'
```

If the instruction should be retired, use this command instead of editing. Give a reason so you can see why you retired the record later. [Memories API](https://hindsight.vectorize.io/developer/api/memories)

```bash
MEMORY_URL="$BANK_URL/memories/$MEMORY_ID"
curl --fail-with-body --silent --show-error -X PATCH "$MEMORY_URL" \
  -H 'Content-Type: application/json' \
  --data '{"state":"invalidated","reason":"The daily report no longer uses this script."}'
```

:::warning
Reprocessing a source document runs extraction again on the document's stored original text. The new facts come from that text, so a fact you edited or invalidated can come back. Hindsight needs the stored original text to reprocess a document. [Memories API](https://hindsight.vectorize.io/developer/api/memories)
:::

## 3. Check the record and repeat recall

Fetch the same ID. Check the new `text` after an edit or check for `state: invalidated` after retirement. [Fetch a single memory unit](https://hindsight.vectorize.io/developer/api/memories#fetch-a-single-memory-unit)

```bash
curl --fail-with-body --silent --show-error "$MEMORY_URL"
```

Repeat the recall query that exposed the wrong fact. If another record gives the same instruction, inspect that record before making another change. [Recall API](https://hindsight.vectorize.io/developer/api/recall)

An untouched fact can still appear in recall. After curation, you can check the exact record and see what your agent’s next recall can retrieve.

## Correct one fact

Pick one wrong fact in a test bank and run the three steps above. For background, see how Hindsight [checks stale memory](/blog/2026/06/17/freshness-aware-memory) and [handles conflicting facts](/blog/2026/02/09/resolving-memory-conflicts). If you want to see the request fields first, read the [Memories API curation guide](https://hindsight.vectorize.io/developer/api/memories).
