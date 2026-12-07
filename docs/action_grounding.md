# Action-guided grounding and blocked-source recovery

An execution agent can include one line per cited URL in its final turn-2 reply
when page interaction is required to reveal evidence:

```text
url: {"url": "https://www.commercialcafe.com/commercial-property/us/ca/palo-alto/1117-south-california-avenue/", "instruction": "Click See Details for suite #100"}
```

The line is **not evidence** and must not be written into `summary.json`. The
judge accepts only strict JSON lines whose URL exactly matches a submitted
grounding citation. It rejects duplicate, off-citation, overlong, sign-in,
CAPTCHA, payment, and form-submission instructions. The page-reading agent
receives only the URL and navigation instruction, never the task, claim, or
evaluated JSON. Its observed page text is classified and passed to the existing
record judge. A failed read leaves the ordinary passive capture intact; all
attempts and classifications are recorded in the grounding trace.

The official judge first tries HTTP/Jina and Playwright. If a claim record is
still `source_access_blocked`, it tries each unused official read method once, in
order: the public Santa Clara County TellerOnline UI for its recognized APN API
links, Wayback, and finally the pinned Harbor/Codex worker.
The TellerOnline fallback searches only the APN encoded in the submitted URL,
uses a fresh anonymous browser context, and accepts a result only when the
same-host detail page displays that APN. A direct API HTTP 400 is reported as
`http_bad_request`, not the subsequent browser's `status=None` error.
After a method returns readable content, the blocked records are judged again
against that capture. It stops when those records have a verdict or all official
methods have failed. Every first-pass `not_matched` or `page_access_issue` record
also receives one independent exact-URL Harbor/Codex recapture and a second
same-policy match judgment. The trace records every attempt and rejudgment in
`fallback_rounds`, `post_not_match_agentic_recheck`, and
`fallback_summary`. Its `access_issues` entries retain the original failure
classification, all attempted methods, and whether recovery succeeded.

Valid `url:` navigation hints are parsed and may be given to the Codex fallback.
Without a hint, Codex receives a claim-blind universal retrieval goal to read the
full meaningful public page, dismiss nonessential overlays, and expand
read-more/details controls. The Codex worker is a pinned Codex release that
runs inside the Harbor verifier container: as an unprivileged user, with a
private home and scratch directory and none of the judge's environment, for at
most 300 seconds per URL and 1,500 seconds per judge run. That needs a Codex
login for the worker
(`EVERYDAYBENCH_GROUNDING_CODEX_API_KEY`, or a Codex `auth.json` passed with the
launcher's `--grounding-codex-auth`); without one the attempt is recorded as
`harbor_agent_unavailable` and judging continues. Each attempt records its
`runner` (`in_container_codex`). The worker runs one turn
and does not require the benchmark agent's two-turn outcome-schema marker. It
receives neither the evaluated claim nor outcome JSON.
When the execution agent supplied a validated `url:` hint, the final Codex
worker performs that same-site navigation before writing `web_content.txt` and
must also write its observed `final_url.txt`; without a hint it uses the
universal retrieval goal. A guided capture without an observed same-host final
URL is rejected, rather than attributing text to the starting URL.
