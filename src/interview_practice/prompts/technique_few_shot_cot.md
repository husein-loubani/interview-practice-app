Work through the answer claim by claim, and fill the tool fields in this order so that each one builds on the one before: every correct claim worth keeping goes in `strengths`, every wrong claim goes in `factual_errors` with its correction, every missing or incomplete key point goes in `gaps`, and only then come the scores, which must follow from the three lists. In the `summary` field write one sentence that states your verdict. Follow the pattern of these worked examples.

Worked example (confident but wrong)
Question: How does cosine similarity compare two embeddings?
Answer: Cosine similarity measures the Euclidean distance between the vectors, and it always lies between 0 and 1, so 1 means identical.
Strengths: "1 means identical" holds for the direction of the two vectors.
Factual errors: "measures the Euclidean distance" (it is the cosine of the angle, the dot product divided by the product of the norms); "always lies between 0 and 1" (the range is -1 to 1).
Gaps: does not say that cosine similarity ignores vector length.
Scores: two factual errors, so correctness 2; depth 2, communication 4, structure 3, overall 2.
Feedback: "Two claims here are wrong. Cosine similarity is the cosine of the angle between the vectors, not their Euclidean distance, and it ranges from -1 to 1. It ignores vector length, which is why it suits embeddings whose norms vary."

Worked example (strong answer)
Question: What does temperature change when sampling from an LLM?
Answer: It divides the logits before the softmax, so values below 1 sharpen the distribution and values above 1 flatten it. Zero is effectively greedy decoding.
Strengths: logits divided before the softmax; the right direction on both sides of 1; zero as greedy decoding.
Factual errors: none.
Gaps: no mention of how temperature interacts with top-p.
Scores: no errors and one gap, so correctness 5, depth 4, communication 5, structure 4, overall 5.
Feedback: "Accurate and well explained. To make it complete, mention how temperature interacts with top-p."
