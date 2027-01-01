
import time
import json

from statistics import mean
from pathlib import Path

from search import search_notes
from embed import get_embedding_model


TOP_K = 5

TEST_CASES = [
    {
        "question": "What is a neural network?",
        "expected_module": "Module 1",
        "should_retrieve": True
    },
    {
        "question": "Explain the benefits of neural networks.",
        "expected_module": "Module 1",
        "should_retrieve": True
    },
    {
        "question": "How does the human brain differ from a digital computer?",
        "expected_module": "Module 1",
        "should_retrieve": True
    },
    {
        "question": "Explain the nonlinearity property of neural networks.",
        "expected_module": "Module 1",
        "should_retrieve": True
    },
    {
        "question": "What is a multilayer perceptron?",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "Explain the backpropagation algorithm.",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "What is the role of hidden neurons?",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "Explain momentum in backpropagation.",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "What is the credit assignment problem?",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "Explain the initialization of synaptic weights.",
        "expected_module": "Module 2",
        "should_retrieve": True
    },
    {
        "question": "What is the capital of Japan?",
        "expected_module": None,
        "should_retrieve": False
    },
    {
        "question": "How to cook biryani?",
        "expected_module": None,
        "should_retrieve": False
    },
    {
        "question": "Who won the FIFA World Cup in 2022?",
        "expected_module": None,
        "should_retrieve": False
    },
    {
        "question": "What are the tourist attractions in Paris?",
        "expected_module": None,
        "should_retrieve": False
    },
    {
        "question": "How do I bake a chocolate cake?",
        "expected_module": None,
        "should_retrieve": False
    }
]


def evaluate():

    print("=" * 65)
    print("COLLEGE NOTES RAG - RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Total questions:", len(TEST_CASES))
    print("Top K:", TOP_K)

    # Warm up embedding model before measuring latency
    model = get_embedding_model()
    model.encode("Warm up retrieval model")

    evaluation_results = []

    supported_count = 0
    unsupported_count = 0

    accepted_count = 0
    rejected_count = 0

    correct_decisions = 0
    source_hits = 0

    reciprocal_ranks = []
    similarity_scores = []
    latencies = []

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]
        expected_module = test["expected_module"]
        should_retrieve = test["should_retrieve"]

        start_time = time.perf_counter()

        results = search_notes(
            question,
            top_k=TOP_K,
            verbose=False
        )

        latency = time.perf_counter() - start_time
        latencies.append(latency)

        retrieved = bool(
            results and results["documents"][0]
        )

        decision_correct = retrieved == should_retrieve

        if decision_correct:
            correct_decisions += 1

        source_hit = False
        reciprocal_rank = 0.0
        top_similarity = None
        retrieved_sources = []

        if should_retrieve:

            supported_count += 1

            if retrieved:
                accepted_count += 1

        else:

            unsupported_count += 1

            if not retrieved:
                rejected_count += 1

        if retrieved:

            metadatas = results["metadatas"][0]
            similarities = results["similarities"][0]

            top_similarity = float(similarities[0])

            if should_retrieve:
                similarity_scores.append(top_similarity)

            for rank, metadata in enumerate(
                metadatas, start=1
            ):

                filename = metadata["filename"]
                page = metadata["page"]

                retrieved_sources.append({
                    "rank": rank,
                    "filename": filename,
                    "page": page,
                    "similarity": float(
                        similarities[rank - 1]
                    )
                })

                if (
                    should_retrieve
                    and expected_module
                    and expected_module.lower()
                    in filename.lower()
                    and not source_hit
                ):

                    source_hit = True
                    reciprocal_rank = 1 / rank

        if should_retrieve:

            reciprocal_ranks.append(reciprocal_rank)

            if source_hit:
                source_hits += 1

        passed = decision_correct and (
            not should_retrieve or source_hit
        )

        print("\n" + "-" * 65)
        print(f"Test {index}: {question}")
        print("Expected retrieval:", should_retrieve)
        print("Actual retrieval:", retrieved)
        print("Expected module:", expected_module)
        print("Source hit:", source_hit)
        print("Top similarity:", top_similarity)
        print(f"Latency: {latency:.4f} seconds")
        print("Status:", "PASS" if passed else "FAIL")

        for source in retrieved_sources:

            print(
                f"  Rank {source['rank']}: "
                f"{source['filename']} | "
                f"Page {source['page']} | "
                f"Similarity: {source['similarity']:.4f}"
            )

        evaluation_results.append({
            "question": question,
            "expected_module": expected_module,
            "expected_retrieval": should_retrieve,
            "actual_retrieval": retrieved,
            "decision_correct": decision_correct,
            "source_hit": source_hit,
            "reciprocal_rank": reciprocal_rank,
            "top_similarity": top_similarity,
            "latency_seconds": latency,
            "passed": passed,
            "sources": retrieved_sources
        })

    total_tests = len(TEST_CASES)

    passed_tests = sum(
        result["passed"]
        for result in evaluation_results
    )

    metrics = {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": total_tests - passed_tests,
        "overall_pass_rate": passed_tests / total_tests,
        "decision_accuracy": correct_decisions / total_tests,
        "acceptance_rate": accepted_count / supported_count,
        "rejection_rate": rejected_count / unsupported_count,
        "module_hit_rate_at_5": source_hits / supported_count,
        "module_mrr_at_5": mean(reciprocal_ranks),
        "average_top_similarity": (
            mean(similarity_scores)
            if similarity_scores else 0.0
        ),
        "average_latency_seconds": mean(latencies)
    }

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    print("Total tests:", total_tests)
    print("Passed:", passed_tests)
    print("Failed:", total_tests - passed_tests)

    print(
        f"Overall pass rate: "
        f"{metrics['overall_pass_rate']:.2%}"
    )

    print(
        f"Decision accuracy: "
        f"{metrics['decision_accuracy']:.2%}"
    )

    print(
        f"Acceptance rate: "
        f"{metrics['acceptance_rate']:.2%}"
    )

    print(
        f"Rejection rate: "
        f"{metrics['rejection_rate']:.2%}"
    )

    print(
        f"Module Hit Rate@5: "
        f"{metrics['module_hit_rate_at_5']:.2%}"
    )

    print(
        f"Module MRR@5: "
        f"{metrics['module_mrr_at_5']:.4f}"
    )

    print(
        f"Average top similarity: "
        f"{metrics['average_top_similarity']:.4f}"
    )

    print(
        f"Average retrieval latency: "
        f"{metrics['average_latency_seconds']:.4f} seconds"
    )

    report = {
        "configuration": {
            "top_k": TOP_K,
            "retrieval": "Semantic + BM25 + RRF"
        },
        "metrics": metrics,
        "results": evaluation_results
    }

    output_path = Path("evaluation_results.json")

    output_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nReport saved:", output_path)
    print("=" * 65)


if __name__ == "__main__":

    evaluate()
