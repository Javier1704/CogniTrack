
import requests
import re


MODEL_NAME = "qwen2.5:3b"

OLLAMA_URL = "http://localhost:11434/api/generate"


def generate_text(prompt, temperature=0.3):

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 512
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    return result["response"].strip()




def generate_passage(max_attempts=3):

    MIN_WORDS = 45
    MAX_WORDS = 80

    prompt = """
    Write a reading passage consisting of
    exactly five complete sentences.

    Each sentence should contain approximately
    ten to fifteen words.

    Here is an example of the expected length
    and writing style:

    The morning sun shone through the kitchen window.
    A woman prepared a warm cup of tea and sat beside
    the window. Outside, birds were singing in the
    trees. After breakfast, she walked to the nearby
    park, where she enjoyed the fresh air and watched
    people walking along the garden path.

    Now write a NEW passage about visiting a market,
    a library, or spending time in a garden.

    Requirements:
    - Use simple everyday English.
    - Write approximately 60 words.
    - Use five complete sentences.
    - Do not include a title.
    - Do not include explanations.
    - Return only the passage.
    """

    for attempt in range(1, max_attempts + 1):

        print(f"Generating passage: Attempt {attempt}")

        passage = generate_text(
            prompt,
            temperature=0.6
        )

        word_count = len(re.findall(
            r"\b\w+(?:['’]\w+)*\b",
            passage
        ))

        print(f"\nGenerated passage:\n{passage}")
        print(f"\nWord count: {word_count}")

        if MIN_WORDS <= word_count <= MAX_WORDS:

            print("Passage accepted!")

            return passage

        # Give the AI specific feedback
        prompt += f"""

        Your previous response contained {word_count}
        words, which is outside the required range.

        Rewrite the passage with approximately
        60 words and five complete sentences.
        Return only the rewritten passage.
        """

    raise ValueError(
        "Unable to generate a suitable passage "
        f"after {max_attempts} attempts."
    )



if __name__ == "__main__":

    print("Generating reading passage...\n")

    passage = generate_passage()

    print(passage)