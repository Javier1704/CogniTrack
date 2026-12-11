from analysis import analyse_reading
from pprint import pprint


reference = (
    "The morning sun filled the garden with warmth."
)

transcript = (
    "The morning sun filled the park with warmth."
)

result = analyse_reading(
    reference,
    transcript
)

pprint(result)