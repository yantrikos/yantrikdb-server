# Current episode candidates

`POST /v1/recall/episode-candidates` supplies bounded candidates to an episode selector such as the one in the YantrikDB Python package. The server performs one authorized retrieval per request. Selection across multiple responses runs on the client.

Send the usual bearer token. The request requires a nonempty query and one explicit namespace. Optional filters are memory_type, domain, source and a closed time_window of two Unix timestamps. Both endpoints are inclusive. Equal endpoints select a session timestamp. The route rejects unknown request fields including top_k and include_superseded. A deployment with a recall cap below 40 will reject the request under the existing admission policy.

```json
{
  "query": "Where did Maya book the exhibit?",
  "namespace": "team",
  "time_window": [1772409600, 1772409600]
}
```

A successful response contains episode_version equal to 1, results and total. It returns at most 40 active records, retaining the engine scores. Only speaker, session_id and turn_index are forwarded from record metadata. For example, two neighboring turns can be stored with the same session_id and consecutive integer turn_index values. Use trusted author labels and never reuse a position in the same session.

This endpoint disables graph expansion, consolidation history, superseded results and access reinforcement. Each request follows the usual tenant and admission checks. Multiple calls are separate reads. Clients should reject an unknown version, scope mismatch or failed request. Falling back silently to a generic recall endpoint on old servers could change the candidate set and access counts.
