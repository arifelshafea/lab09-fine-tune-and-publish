"""Explore the Lakeshore Bike Share support ticket dataset."""

from tickets_data import LABELS, make_tickets


# Generate the original dataset using the required default arguments.
def main():
    tickets = make_tickets()

    # Display the dataset size and column names.
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Total messages: {len(tickets)}")
    print(f"Columns: {tickets.columns.tolist()}")

    # Check for missing values.
    print("\nMissing values:")
    print(tickets.isna().sum())

    # Display the number and percentage of messages in each queue.
    print("\nLabel counts:")
    print(tickets["label"].value_counts())

    print("\nLabel percentages:")
    print(tickets["label"].value_counts(normalize=True).mul(100).round(2))

    # Check whether every ticket has a unique identifier.
    print("\nUnique ticket IDs:")
    print(tickets["ticket_id"].is_unique)

    # Examine repeated message text.
    print("\nDuplicate message texts:")
    print(tickets["text"].duplicated().sum())

    # Display twelve randomly selected messages from each queue.
    for label in LABELS:
        print("\n" + "=" * 60)
        print(f"QUEUE: {label}")
        print("=" * 60)

        examples = tickets[tickets["label"] == label].sample(n=12, random_state=42)

        for number, message in enumerate(examples["text"], start=1):
            print(f"{number}. {message}")

    # Examine an example of vague text assigned to different labels.
    print("\n" + "=" * 60)
    print("VAGUE MESSAGES")
    print("=" * 60)

    vague = tickets[
        tickets["text"].str.contains(
            "This happened again today.",
            regex=False,
        )
    ]

    print(f"Matching messages: {len(vague)}")
    print("\nLabels assigned to these messages:")
    print(vague["label"].value_counts())

    print("\nExample vague messages:")
    print(vague[["text", "label"]].head(12).to_string(index=False))


# Run the exploration when this script is executed directly.
if __name__ == "__main__":
    main()
