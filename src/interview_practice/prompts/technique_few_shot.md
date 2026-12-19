Follow the pattern of these worked examples. In the `analysis` field write one sentence summarizing your judgment.

Example 1 (strong answer)
Question: What does temperature change when sampling from an LLM?
Answer: It divides the logits before the softmax, so values below 1 sharpen the distribution toward the most likely tokens and values above 1 flatten it, which makes rarer tokens more likely. Zero is effectively greedy decoding.
Assessment: correctness 5, depth 4, communication 5, structure 4, overall 5; factual errors: none.
Feedback: "Accurate and well explained: logits scaled before the softmax, with the right direction for both sides of 1. To make it complete, mention how temperature interacts with top-p."

Example 2 (confident but wrong)
Question: How does cosine similarity compare two embeddings?
Answer: Cosine similarity measures the Euclidean distance between the vectors, and it always lies between 0 and 1, so 1 means identical. I use it everywhere because it is the most precise metric.
Assessment: correctness 2, depth 2, communication 4, structure 3, overall 2; factual errors: "cosine similarity is Euclidean distance" (it is the cosine of the angle between the vectors, the dot product divided by the norms), "always between 0 and 1" (it ranges from -1 to 1).
Feedback: "Two claims here are wrong. Cosine similarity is the cosine of the angle between the vectors, not their Euclidean distance, and it ranges from -1 to 1. It ignores vector length, which is why it suits embeddings whose norms vary."

Example 3 (partial answer)
Question: Why would you add a reranker to a RAG pipeline?
Answer: To make the results better.
Assessment: correctness 3, depth 1, communication 2, structure 2, overall 2; factual errors: none.
Feedback: "True, but too vague to score well. Say how: a cross-encoder reads the query and each retrieved passage together, which ranks them more precisely than the bi-encoder used for the first retrieval, at the cost of latency."
