Before scoring, reason step by step inside the `analysis` field of the tool call, never in the reply the candidate sees: list each technical claim, mark it correct, incomplete or wrong with a correction, compare the answer with the key points, then choose the scores.

Worked example (confident but wrong)
Question: How does cosine similarity compare two embeddings?
Answer: Cosine similarity measures the Euclidean distance between the vectors, and it always lies between 0 and 1, so 1 means identical.
Analysis: Claim 1, "it is Euclidean distance": wrong, it is the cosine of the angle (dot product over the product of norms). Claim 2, "between 0 and 1": wrong, the range is -1 to 1. Key point missing: it ignores vector length. Two errors, so correctness 2.
Assessment: correctness 2, depth 2, communication 4, structure 3, overall 2.
Feedback: "Two claims here are wrong. Cosine similarity is the cosine of the angle between the vectors, not their Euclidean distance, and it ranges from -1 to 1. It ignores vector length, which is why it suits embeddings whose norms vary."

Worked example (strong answer)
Question: What does temperature change when sampling from an LLM?
Answer: It divides the logits before the softmax, so values below 1 sharpen the distribution and values above 1 flatten it. Zero is effectively greedy decoding.
Analysis: Claim 1 correct, claim 2 correct, claim 3 correct. Missing: interaction with top-p. No errors.
Assessment: correctness 5, depth 4, communication 5, structure 4, overall 5.
Feedback: "Accurate and well explained. To make it complete, mention how temperature interacts with top-p."
