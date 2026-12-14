
from pathlib import Path
import pandas as pd
import re
import sys


# ==================================================
# PATH CONFIGURATION
# ==================================================

# Script location: project/scripts/combine.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "unified_sentiment.csv"

NEPSEE_FILE = RAW_DIR / "nepsee.csv"
ROMANIZED_FILE = RAW_DIR / "romanized_sentiment.csv"
CODE_MIXED_FILE = RAW_DIR / "merged_code_mixed_sentiment.csv"


VALID_LABELS = {"positive", "negative", "neutral"}


# ==================================================
# GENERAL FUNCTIONS
# ==================================================

def clean_text(value):
    """Clean whitespace and missing text."""

    if pd.isna(value):
        return None

    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)

    return text if text else None


def normalize_label(value):
    """Normalize sentiment labels."""

    if pd.isna(value):
        return None

    label = str(value).strip().lower()

    mapping = {
        "positive": "positive",
        "pos": "positive",
        "negative": "negative",
        "neg": "negative",
        "neutral": "neutral",
        "neu": "neutral"
    }

    return mapping.get(label)


def detect_script(text):
    """
    Detect the writing system.

    Devanagari only -> devanagari
    Latin only      -> romanized
    Both            -> code_mixed
    """

    if not text:
        return None

    has_devanagari = bool(
        re.search(r"[\u0900-\u097F]", text)
    )

    has_latin = bool(
        re.search(r"[A-Za-z]", text)
    )

    if has_devanagari and has_latin:
        return "code_mixed"

    if has_devanagari:
        return "devanagari"

    if has_latin:
        return "romanized"

    return None


def read_csv(file_path):
    """Read a CSV after checking that it exists."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    return pd.read_csv(
        file_path,
        dtype=str,
        encoding="utf-8-sig"
    )


def validate_columns(df, required_columns, filename):

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def get_label_column(df, filename):
    """Find the sentiment column."""

    if "sentiment" in df.columns:
        return "sentiment"

    if "label" in df.columns:
        return "label"

    raise ValueError(
        f"{filename} must contain 'sentiment' or 'label'."
    )


# ==================================================
# NEPSEE DATASET
# ==================================================
def prepare_nepsee():

    print("\nProcessing NEPSEE dataset...")

    df = read_csv(NEPSEE_FILE)

    validate_columns(
        df,
        ["item_id", "tweet_id", "sentence_text", "label3"],
        NEPSEE_FILE.name
    )

    result = pd.DataFrame()

    # Each sentence has its own unique item_id.
    item_ids = df["item_id"].apply(clean_text)

    # Sentences from the same tweet share a group_id.
    tweet_ids = df["tweet_id"].apply(clean_text)

    result["id"] = "nepsee_" + item_ids

    result["group_id"] = [
        f"nepsee_tweet_{tweet_id}" if tweet_id
        else f"nepsee_item_{item_id}"
        for tweet_id, item_id in zip(tweet_ids, item_ids)
    ]

    result["text"] = df["sentence_text"].apply(clean_text)

    result["sentiment"] = df["label3"].apply(
        normalize_label
    )

    result["script"] = result["text"].apply(detect_script)

    return result

# ==================================================
# ROMANIZED SENTIMENT DATASET
# ==================================================

def prepare_romanized():

    print("\nProcessing Romanized sentiment dataset...")

    df = read_csv(ROMANIZED_FILE)

    validate_columns(
        df,
        ["id", "Comment", "Devnagri", "label"],
        ROMANIZED_FILE.name
    )

    records = []

    for _, row in df.iterrows():

        original_id = str(row["id"]).strip()

        sentiment = normalize_label(row["label"])

        romanized_text = clean_text(row["Comment"])
        devanagari_text = clean_text(row["Devnagri"])

        group_id = f"romanized_pair_{original_id}"

        # Romanized version
        if romanized_text and sentiment:

            records.append({
                "id": f"romanized_{original_id}",
                "group_id": group_id,
                "text": romanized_text,
                "sentiment": sentiment,
                "script": "romanized"
            })

        # Devanagari version
        if devanagari_text and sentiment:

            records.append({
                "id": f"romanized_dev_{original_id}",
                "group_id": group_id,
                "text": devanagari_text,
                "sentiment": sentiment,
                "script": "devanagari"
            })

    return pd.DataFrame(records)


# ==================================================
# CODE-MIXED DATASET
# ==================================================

def prepare_code_mixed():

    print("\nProcessing merged code-mixed dataset...")

    df = read_csv(CODE_MIXED_FILE)

    validate_columns(
        df,
        ["id", "text"],
        CODE_MIXED_FILE.name
    )

    label_column = get_label_column(
        df,
        CODE_MIXED_FILE.name
    )

    result = pd.DataFrame()

    original_ids = df["id"].astype(str).str.strip()

    result["id"] = "code_mixed_" + original_ids
    result["group_id"] = "code_mixed_" + original_ids

    result["text"] = df["text"].apply(clean_text)

    result["sentiment"] = df[label_column].apply(
        normalize_label
    )

    result["script"] = result["text"].apply(
        detect_script
    )

    return result


# ==================================================
# COMBINE DATASETS
# ==================================================

def combine_datasets():

    print("=" * 55)
    print("NEPALI SENTIMENT DATASET COMBINATION")
    print("=" * 55)

    print("\nChecking input paths...")

    for file_path in [
        NEPSEE_FILE,
        ROMANIZED_FILE,
        CODE_MIXED_FILE
    ]:
        print(
            f"{file_path.name}: "
            f"{'FOUND' if file_path.exists() else 'MISSING'}"
        )

    nepsee = prepare_nepsee()
    romanized = prepare_romanized()
    code_mixed = prepare_code_mixed()

    print("\nCombining datasets...")

    combined = pd.concat(
        [nepsee, romanized, code_mixed],
        ignore_index=True
    )

    # Required column order
    combined = combined[
        ["id", "group_id", "text", "sentiment", "script"]
    ]

    # Remove rows with missing required fields
    before_cleaning = len(combined)

    combined = combined.dropna(
        subset=[
            "id",
            "group_id",
            "text",
            "sentiment",
            "script"
        ]
    )

    # Keep only valid sentiment labels
    combined = combined[
        combined["sentiment"].isin(VALID_LABELS)
    ]

    removed_invalid = before_cleaning - len(combined)

    # Remove exact duplicate records while preserving
    # distinct group relationships.
    before_duplicates = len(combined)

    combined = combined.drop_duplicates(
        subset=["group_id", "text", "sentiment", "script"],
        keep="first"
    )

    removed_duplicates = before_duplicates - len(combined)

    combined = combined.reset_index(drop=True)

    # Check ID uniqueness
    if combined["id"].duplicated().any():
        duplicate_ids = combined.loc[
            combined["id"].duplicated(keep=False),
            "id"
        ].tolist()

        raise ValueError(
            f"Duplicate IDs detected. Examples: {duplicate_ids[:10]}"
        )

    # Save output
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # ==================================================
    # SUMMARY
    # ==================================================

    print("\n" + "=" * 55)
    print("DATASET COMBINATION COMPLETED")
    print("=" * 55)

    print(f"\nOutput: {OUTPUT_FILE}")

    print(f"\nTotal records: {len(combined)}")

    print(f"Invalid/missing rows removed: {removed_invalid}")

    print(f"Duplicate rows removed: {removed_duplicates}")

    print(
        f"Unique groups: "
        f"{combined['group_id'].nunique()}"
    )

    print("\nSentiment distribution:")
    print(
        combined["sentiment"].value_counts().to_string()
    )

    print("\nScript distribution:")
    print(
        combined["script"].value_counts().to_string()
    )

    print("\nRecords by dataset:")
    for prefix in [
        "nepsee_",
        "romanized_",
        "code_mixed_"
    ]:
        count = combined["id"].str.startswith(prefix).sum()
        print(f"{prefix}: {count}")

    print("\nFirst five records:")
    print(combined.head().to_string(index=False))

    print("\nUnified dataset saved successfully.")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    try:
        combine_datasets()

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
