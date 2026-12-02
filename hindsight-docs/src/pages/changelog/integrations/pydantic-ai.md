---
hide_table_of_contents: true
---

import PageHero from '@site/src/components/PageHero';

<PageHero title="Pydantic AI Changelog" subtitle="hindsight-pydantic-ai — persistent memory tools for Pydantic AI agents." />

[← Pydantic AI integration](/sdks/integrations/pydantic-ai)

## [0.5.0](https://github.com/vectorize-io/hindsight/tree/integrations/pydantic-ai/v0.5.0)

[Commits in this release →](https://github.com/vectorize-io/hindsight/commits/integrations/pydantic-ai/v0.5.0)

**Features**

- Added the `HindsightMemory` capability: memory tools and auto-recalled memories for a Pydantic AI agent in one object. Pydantic AI 2.x is now supported and tested; the minimum is `pydantic-ai-slim` 1.71.0 (was 1.0.0).<span style={{color: "var(--ifm-color-emphasis-500)", margin: "0 0.3em"}}>·</span><a href="https://github.com/nicoloboschi" target="_blank" rel="noopener noreferrer" style={{color: "var(--ifm-color-primary)", textDecoration: "none", display: "inline-flex", alignItems: "center", gap: "4px", verticalAlign: "middle"}}><img src="https://github.com/nicoloboschi.png?size=40" alt="@nicoloboschi" width="18" height="18" style={{borderRadius: "50%"}} />@nicoloboschi</a><span style={{color: "var(--ifm-color-emphasis-500)", margin: "0 0.3em"}}>·</span><a href="https://github.com/vectorize-io/hindsight/commit/b2034e033" target="_blank" rel="noopener noreferrer" style={{fontFamily: "var(--ifm-font-family-monospace, monospace)", fontSize: "0.85em", color: "var(--ifm-color-emphasis-600)"}}>b2034e033</a>

## [0.4.20](https://github.com/vectorize-io/hindsight/tree/integrations/pydantic-ai/v0.4.20)

**Features**

- Added Pydantic AI integration to provide persistent agent memory in Hindsight. ([`cab5a40f`](https://github.com/vectorize-io/hindsight/commit/cab5a40f))

**Improvements**

- Set an identifying User-Agent header on all HTTP requests made by clients. ([`9372462e`](https://github.com/vectorize-io/hindsight/commit/9372462e))
- Added a PEP 561 py.typed marker so type checkers recognize bundled type hints. ([`d054b884`](https://github.com/vectorize-io/hindsight/commit/d054b884))
- Updated dependencies to address critical and high-severity security vulnerabilities. ([`ee4510a7`](https://github.com/vectorize-io/hindsight/commit/ee4510a7))
