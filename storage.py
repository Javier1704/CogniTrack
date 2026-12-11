
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"

HISTORY_FILE = DATA_DIR / "history.csv"


def initialise_storage():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def load_history(task_type=None, passage_id=None):

    initialise_storage()

    if not HISTORY_FILE.exists():
        return pd.DataFrame()

    history = pd.read_csv(HISTORY_FILE)

    # Compatibility with older recordings
    if "task_type" not in history.columns:
        history["task_type"] = "free_speech"

    history["task_type"] = history["task_type"].fillna(
        "free_speech"
    )

    if "passage_id" not in history.columns:
        history["passage_id"] = ""

    history["passage_id"] = history["passage_id"].fillna("")

    # Filter according to assessment mode
    if task_type is not None:

        history = history[
            history["task_type"] == task_type
        ]

    # Filter according to reading passage
    if passage_id is not None:

        history = history[
            history["passage_id"] == passage_id
        ]

    return history.reset_index(drop=True)


def save_session(
    features,
    task_type="free_speech",
    passage_id=""
):

    initialise_storage()

    session = {
        **features,
        "session_id": str(uuid4()),
        "timestamp": datetime.now().astimezone().isoformat(),
        "task_type": task_type,
        "passage_id": passage_id
    }

    new_session = pd.DataFrame([session])

    # Retrieve all sessions, without filtering
    history = load_history()

    updated_history = pd.concat(
        [history, new_session],
        ignore_index=True
    )

    updated_history.to_csv(
        HISTORY_FILE,
        index=False
    )

    return session


if __name__ == "__main__":

    print("\nAll historical sessions:")
    print(load_history())

    print("\nFree speech sessions:")
    print(load_history(task_type="free_speech"))

    print("\nGuided reading sessions:")
    print(load_history(task_type="guided_reading"))
