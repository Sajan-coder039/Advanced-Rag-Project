
# evaluation/dataset.py

# Replace the empty relevant_chunk_ids with IDs of
# manually verified relevant chunks from your corpus.

EVALUATION_DATASET = [
    {
        "query_id": "q1",
        "question": "What is the objective of ImageNet?",
        "relevant_chunk_ids": ["972", "973"],
    },
    {
        "query_id": "q2",
        "question": "What is the role of activation functions in neural networks?",
        "relevant_chunk_ids": ["612", "614", "615", "617", "618", "2796"],
    },
    {
        "query_id": "q3",
        "question": "Explain the difference between supervised and unsupervised learning.",
        "relevant_chunk_ids": ["2100", "2101"],
    },
    {
        "query_id": "q4",
        "question": "What is the purpose of backpropagation?",
        "relevant_chunk_ids": ["768", "769", "2843"],
    },
    {
        "query_id": "q5",
        "question": "How do convolutional neural networks process images?",
        "relevant_chunk_ids": ["948", "949", "950", "951", "952", "2925"],
    },
]
