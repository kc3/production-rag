# production-rag
Production RAG: hybrid BM25+vector retrieval, reranking, cited answers, Ragas-gated CI

# RAG System
Problem · Architecture diagram · Live demo · Run locally · Deploy · Design decisions · Next steps

## TODO
- [ ] Once the repo is public, enable secret scanning and push protection:
  ```
  gh api -X PATCH repos/kc3/production-rag \
    -F "security_and_analysis[secret_scanning][status]=enabled" \
    -F "security_and_analysis[secret_scanning_push_protection][status]=enabled"
  ```
  This returns 422 while the repo is private, because secret scanning there requires GitHub Advanced Security.