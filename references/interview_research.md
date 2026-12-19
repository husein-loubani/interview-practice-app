# What an AI Engineer interview tests (requirement 1)

The brief asks for research into the kind of interview preparation the app should support. The target role is AI Engineer (applied AI, LLM engineering), the role Hussein is preparing for.

## What the loops look like in 2026

Candidate reports and preparation guides from 2026 describe a loop of four or five rounds, of which at most one is a classic algorithms interview ([techinterview.org](https://www.techinterview.org/post/3233476824/ai-engineer-interview-rag-agents-evals/), [Exponent](https://www.tryexponent.com/blog/ai-engineer-interview-questions)). The rounds that recur are:

| Round | What it probes | Example prompt from the reports |
|---|---|---|
| LLM fundamentals | tokens, attention, sampling settings, context windows, fine-tuning against prompting | "What changes when you raise the temperature?" |
| RAG and retrieval | chunking, embeddings, vector search, hybrid search, reranking, retrieval metrics (recall, precision, MRR) | "Design an enterprise document Q&A system using RAG" ([EPAM report on LeetCode](https://leetcode.com/discuss/post/7876633/epam-systems-senior-ai-engineer-intervie-4l0h/)) |
| Evaluation and guardrails | test sets, LLM-as-a-judge and its biases, faithfulness, prompt injection | "How would you evaluate an LLM application before and after deployment?" |
| Agents and tool use | function calling, loops, error handling, orchestration | LangChain's loop starts with a take-home that builds an agent ([Dataford](https://dataford.io/roles/ai-engineer)) |
| AI system design | cost, latency, reliability, serving, caching | "An insurance-claims agent with RAG that keeps token cost under control" |
| Coding | Python for AI services: async calls, retries, validation | live coding or a take-home |
| Project deep dive and behavioral | ownership, trade-offs, collaboration (STAR answers) | "Tell me about a project that failed" |

Anthropic's Applied AI Engineer process, as one guide describes it, adds a customer-conversation simulation to a recruiter screen, a technical screen, coding and a design-heavy onsite ([DesignGurus](https://www.designgurus.io/blog/anthropic-ai-engineer-interview), [Educative](https://www.educative.io/courses/forward-deployed-engineer/interview-guide-anthropic-applied-ai-engineers)). Most of this evidence comes from candidates and preparation sites rather than company documentation, and processes differ by employer.

## What this means for the app

- **Tracks:** the eight rounds above become the eight interview tracks in `config.TRACKS`, so a candidate can drill the round they fear most.
- **Feedback on correctness, not only delivery:** these loops reward precise technical claims, and a confident but wrong statement is the most expensive mistake a candidate can make. The evaluation's primary metric is therefore the share of planted factual errors the interviewer catches.
- **Difficulty and personas:** junior and senior loops differ mostly in depth (trade-offs, numbers, failure modes), which the easy, medium and hard levels mirror; the strict persona imitates a bar-raiser.
- **Job ad tailoring:** loops vary by employer, so the app takes the job description and turns it into the prep plan and into tailored questions.
- **Security as a topic:** prompt injection is itself an interview topic, so the defenses must let candidates talk about it while refusing actual injection attempts.
