
import json

from pathlib import Path
from uuid import uuid4

from llm import generate_passage


DATA_DIR = Path(__file__).resolve().parent / "data"

PASSAGE_FILE = DATA_DIR / "passage.json"


def get_passage():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Retrieve an existing passage
    if PASSAGE_FILE.exists():

        with open(
            PASSAGE_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # Generate a new passage using AI
    try:

        passage = {
            "passage_id": str(uuid4()),
            "text": generate_passage(),
            "source": "ai_generated"
        }

    except Exception as error:

        print(f"Passage generation failed: {error}")
        print("Using fallback passage.")

        passage = {
            "passage_id": str(uuid4()),
            "text": (
                "The morning sun shone through the kitchen "
                "window. A woman prepared a warm cup of tea "
                "and sat beside the window. Outside, birds "
                "were singing in the trees. After breakfast, "
                "she walked to the nearby park, where she "
                "enjoyed the fresh air and watched people "
                "walking along the garden path."
            ),
            "source": "predefined_fallback"
        }

    # Save it for future assessments
    with open(
        PASSAGE_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            passage,
            file,
            indent=4,
            ensure_ascii=False
        )

    return passage


if __name__ == "__main__":

    passage = get_passage()

    print("\nPassage ID:")
    print(passage["passage_id"])

    print("\nReading passage:")
    print(passage["text"])
