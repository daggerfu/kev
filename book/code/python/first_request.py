from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

client = TypeSafeClient(
    api_key="local",
    base_url="http://127.0.0.1:8009",
    model="kev-latest",
)

response = client.system_one(
    state=(
        "Shoes arrived two weeks late and in the wrong size. "
        "I also see two charges on my card."
    ),
    questions={
        "route": Choice(
            instructions="Which team should handle this message?",
            criteria={
                "billing": "Charges, invoices, refunds and payment problems",
                "returns": "Exchanges, wrong items and damaged goods",
                "technical": "App errors, integrations and account access",
            },
        ),
        "refund": Noul(
            instructions="Is the customer explicitly asking for a refund?",
        ),
        "urgency": Score(
            instructions="How urgently should a human respond?",
            criteria=["Routine", "Soon", "Immediate"],
        ),
    },
)

print(response.choices["route"].choice)
print(response.choices["route"].probabilities)
print(response.nouls["refund"].noul)
print(response.scores["urgency"].score)
