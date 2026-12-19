# Literature Review — Primary Sources

Verified late-2026 arXiv preprints motivating **ChronoMem**.

## 1. Recall or Recheck? Evaluating Memory-Augmented Agents in Evolving Mobile Environments
- **arXiv:** https://arxiv.org/abs/2611.37136
- **Date:** November 2026
- **Authors:** Qiyi Wang et al.
- **Key Reported Results (Qwen3.8-Max, 513 tasks across 10 simulated mobile environments):**
  - Without persistent memory: **29.2%** task success
  - Without device search: **18.1%** task success
  - Memory + device search: **56.3%** task success
  - Simple dense retrieval performed comparably to more expensive LLM-based memory backends in their evaluation.
- **ChronoMem Takeaway:** Persistent memory alone can be stale; pairing memory with explicit validity checks and recheck triggers matters.

## 2. Multi-Agent Memory Inconsistency: Where Factual Conflicts Disappear in LLM Agents
- **arXiv:** https://arxiv.org/abs/2611.22245
- **Date:** November 2026
- **Authors:** Hejia Zhang et al.
- **Key Reported Results:**
  - Retrieving both conflicting facts: **50.2%** (single-agent) vs. **68.7%** (multi-agent)
  - Detecting the conflict: **16.2%** (single-agent) vs. **13.2%** (multi-agent)
- **ChronoMem Takeaway:** Retrieval recall does not imply conflict detection — conflicts must be explicitly tracked and surfaced in structured memory.

## 3. TRACE: Governing Memory Validity in Evolving Multi-Agent Systems
- **arXiv:** https://arxiv.org/abs/2609.33517
- **Date:** September 2026
- **Authors:** Wenjun Xiong et al.
- **Focus:** Governing which memories remain valid vs. stale when returning agents rejoin evolving shared environments.
- **ChronoMem Takeaway:** Separate *existence* of a memory from its *validity status* (`active`, `superseded`, `temporary`, `cancelled`, `conflicted`).

## 4. CTXAgent — Self-Controlled Context Management of LLM Agents
- **arXiv:** https://arxiv.org/abs/2610.34425
- **Date:** October 2026
- **Authors:** Matthias Busch et al.
- **Focus:** Agents deciding when to compact, curate, and summarize their own context windows to reduce token cost without degrading performance.
- **ChronoMem Takeaway:** Track token consumption and cost per query alongside accuracy so memory architectures are evaluated on the accuracy–cost frontier.

---

## Reading Notes Template (Fill during Saturday 11 AM – 1 PM)

For each paper, note:
1. Core failure mode demonstrated
2. Exact assumption that breaks in real-world changing environments
3. Evaluation metric we should adopt or adapt in ChronoMem
4. Limitations / open gap our weekend experiment can test
