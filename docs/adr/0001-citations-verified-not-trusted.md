# 0001: The model cites lines; a verifier decides what counts

Status: accepted

## Context

An LLM extracting income from a paystub can misread, reformat or hallucinate a figure. Once a value enters an income calculation, its source is lost. Confidence scores reported by the model are not calibrated, and a confident hallucination looks identical to a correct read.

## Decision

- Documents are presented as numbered lines. For each field the model must return the printed value and a line id.
- A deterministic verifier accepts a field only if all of these hold:
  - the line exists;
  - the value's digits (for money) or text appears on that line;
  - the value parses to its declared type and, for enums, is in the allowed set.
- Unverified fields are kept for the reviewer, but downstream code reads only verified values (`Extraction.get`).
- An unverified or missing required field is a `fail` finding, and the file goes to review.

## Consequences

- A hallucinated or injected number cannot reach qualifying income.
- A correct value that the model read from the wrong line is also rejected. We accept that false rejection: it costs a reviewer a click, while a false acceptance costs a bad loan.
- Swapping providers or prompts does not change the safety property, only the verified rate. The eval tracks that rate.
