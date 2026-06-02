import os
import json

def process_json_files(directory):
    total_files = 0
    scored_files = 0
    high_score_files = 0
    total_score = 0
    max_score = 0

    for filename in os.listdir(directory):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(directory, filename)
        with open(filepath) as f:
            data = json.load(f)

        total_files += 1
        score = data.get("score")

        if score is not None:
            scored_files += 1
            total_score += score
            if score >= 8:
                high_score_files += 1
                print(filename, f"(score={score})")
            if score > max_score:
                max_score = score

    print(f"\nTotal files: {total_files}")
    print(f"Files with a score: {scored_files}")
    if scored_files > 0:
        print(f"Files with score >= 8: {high_score_files} ({high_score_files / scored_files * 100:.2f}%)")
        print(f"Average score: {total_score / scored_files:.2f}")
        print(f"Max score: {max_score}")


directory_path = "result_fast_qwen"

process_json_files(directory_path)
