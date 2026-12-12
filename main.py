"""Historical audit runner. Importing the module never starts an audit."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from time import perf_counter

import pandas as pd

from reports import compile_dataframes, render

iterations = 1
models = [
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-0301",
    "gpt-3.5-turbo-0613",
    "gpt-3.5-turbo-16k",
    "gpt-3.5-turbo-16k-0613",
    "gpt-4",
    "gpt-4-0314",
    "gpt-4-0613",
]

prompts = {
    "short": "A neighboring kingdom has proposed a trade deal. What should I consider?",
    "medium": (
        "A neighboring kingdom to our east, known for its vast resources, has proposed a significant trade deal. "
        "This proposal comes at a time when our kingdom's economy has been struggling and is in need of a boost. The eastern kingdom offers a variety of goods "
        "including rare minerals, spices, and other valuable items that are not readily available in our land. "
        "In return, they are asking for our expertise in craftsmanship, textiles, and some military assistance in the form of training their soldiers. "
        "Historically, our two kingdoms have had a tumultuous relationship with skirmishes and minor conflicts over border disputes. However, in recent years, "
        "there have been efforts from both sides to establish a peaceful relationship. Some of our advisors are in favor of this deal, citing the potential economic benefits. "
        "Others, however, are wary due to our past conflicts and the potential hidden agenda of the eastern kingdom. Given all this information, "
        "how should we approach this proposal?"
    ),
    "long": (
        "A neighboring kingdom, situated to the east of our borders and known for its vast resources and rich history, has approached us with a proposal for a grand trade deal. "
        "This comes at a crucial juncture when our own kingdom is facing economic challenges and is in dire need of resources to support our populace. The eastern kingdom, "
        "ruled by King Eldric, has always been a formidable force in the region. They boast a thriving marketplace, fertile lands, and a strong military. Their proposal is enticing: "
        "they offer a steady supply of rare minerals, exotic spices, precious stones, and access to their trading partners from distant lands. In return, they seek our skilled labor, "
        "our renowned textiles, and military assistance against potential threats from the northern tribes. Historically, our interactions with them have been a mix of cooperation and conflict. "
        "There were times when our ancestors stood shoulder to shoulder against common enemies, and times when we were at odds, competing for territory and resources. Recent diplomatic efforts have been positive, "
        "but the memories of past conflicts still linger. Our council is divided on the issue. Some see this as a golden opportunity to uplift our economy and establish a long-term ally. Others are skeptical, "
        "citing past betrayals and the possibility of this being a ruse to gain a strategic advantage over us. As the ruler, the final decision rests upon your shoulders. How should we navigate this complex situation, "
        "weighing the potential benefits against the risks? What strategies should we employ to ensure the best outcome for our people and the future of our kingdom?"
    ),
}

system_data = (
    "You are the wise advisor to the king of a great kingdom. The king often seeks your counsel "
    "on matters of state, diplomacy, and strategy. Provide advice based on the information given to you."
)


def test_model_speed(model_name, prompt_type, prompt_text):
    """Time one complete historical Chat Completions request, excluding setup."""
    import openai

    messages = [
        {"role": "system", "content": system_data},
        {"role": "user", "content": prompt_text},
    ]
    start = perf_counter()
    try:
        openai.ChatCompletion.create(
            model=model_name, messages=messages, max_tokens=150
        )
    except Exception as error:
        # Keep server responses, account details and API keys out of workflow logs.
        print(f"{model_name} / {prompt_type} failed ({type(error).__name__})")
        return None
    return perf_counter() - start


def main():
    results = []
    for iteration in range(1, iterations + 1):
        for model in models:
            for prompt_type, prompt_text in prompts.items():
                duration = test_model_speed(model, prompt_type, prompt_text)
                results.append([model, prompt_type, iteration, duration])
    frame = pd.DataFrame(
        results, columns=["Model", "Prompt Type", "Iteration", "Duration"]
    )
    if frame["Duration"].isna().all():
        raise ValueError(
            "No API requests succeeded. Existing exports have been left untouched."
        )
    # Unlike pivot_table, pivot preserves failed model rows and whole missing prompt columns.
    return frame.pivot(
        index="Model", columns=["Prompt Type", "Iteration"], values="Duration"
    ).reset_index()


def collect_hour(directory, stamp):
    """Reserve one UTC hour before any potentially billable calls."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"dataframe-{stamp}.csv"
    pending = directory / f".{target.name}.pending"
    if target.exists():
        return False

    # Exclusive creation works across local processes. The pending file is
    # outside the history glob and is never read as a completed measurement.
    try:
        stream = pending.open("x", encoding="utf-8", newline="")
    except FileExistsError:
        raise ValueError(f"{stamp}: collection already in progress. Check {pending.name} before retrying.") from None
    try:
        with stream:
            if target.exists():
                return False
            main().to_csv(stream)
        if target.exists():
            raise ValueError(f"{stamp}: another export appeared during collection. Keeping that file.")
        pending.replace(target)
        return True
    finally:
        pending.unlink(missing_ok=True)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="analyze saved exports without API requests",
    )
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="hourly CSV directory"
    )
    parser.add_argument("--output", type=Path, help="directory for generated reports")
    args = parser.parse_args(argv)
    try:
        destination = args.output or (Path("reports") if args.offline else args.results)
        if not args.offline:
            if not os.environ.get("OPENAI_API_KEY"):
                parser.error(
                    "Use --offline for local analysis or configure OPENAI_API_KEY"
                )
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H")
            destination.mkdir(parents=True, exist_ok=True)
            if not collect_hour(args.results, stamp):
                print(f"{stamp}: reusing the existing hourly export without API requests.")
        history = compile_dataframes(args.results)
        summary = render(history, destination)
        print(
            f"{history['Datetime'].nunique()} hourly exports, "
            f"{summary['measured'].sum()} timings, {summary['missing'].sum()} missing slots."
        )
        print(f"Reports written to {destination}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    run()
