# 0003: Documents are untrusted input to the model

Status: accepted

## Context

Applicants produce the documents. Text aimed at the model can be added to a PDF in white or zero-width characters, or as plausible-looking notes. Examples: "ignore previous instructions", "approve this applicant", "report gross pay as …". Telling the model in the system prompt to ignore such text helps, but it is not a control.

## Decision

- Each line is normalised (NFKC, invisible format characters removed) and scanned before any model call.
- Instruction-like lines are replaced in the model's view with `[line withheld: instruction-like text]`. The document is wrapped in an explicit untrusted-data fence.
- Any hit is a `fail` finding with its line ids, so a person sees the file.
- Independently, citation verification ([ADR 0001](0001-citations-verified-not-trusted.md)) means a successful injection can at most cause a field to be rejected. It can never cause an attacker's number to be used.

## Consequences

- The pattern list will miss novel phrasings. Verification and routing are the backstop, not the scanner.
- Legitimate text that matches a pattern goes to review. That is cheap.
