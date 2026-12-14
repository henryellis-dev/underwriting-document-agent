# 0002: The agent can clear a file; only a person can do anything else

Status: accepted

## Context

Underwriting decisions are regulated. An adverse action needs specific reasons and accountability (ECOA / Regulation B). Document fraud is adversarial, so any automatic rule will eventually be gamed.

## Decision

- The graph has exactly one automatic outcome: `documents_verified`. It is reached only when every required field is verified, no check fails, no injection was found and a qualifying income exists.
- Every other path pauses on a LangGraph `interrupt`, with the findings, the evidence line ids and the income basis. It resumes only with a named reviewer and one of three decisions.
- State is checkpointed per application, so a review can happen hours later on another replica, given a shared checkpointer.

## Consequences

- No automated decline and no automated "refer". The queue contains only files that need a person, each with a reason.
- Routing is measured as a safety metric: recall on defective files must stay at 1.0 on the labelled corpus, and CI enforces it against the baseline.
