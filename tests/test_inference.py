from app.services.inference_service import predict_intent

tests = [
    "i cant login to my account",
    "password reset not working",
    "my account is locked and i cannot access it",
    "i want refund but also cant login",
    "order delivered but i never received it",
    "tracking says delivered but package missing",
    "cancel order but money already deducted",
    "customer care is not replying to my refund issue",
    "amazon app not opening on my phone",
    "i am unable to access my account and support is useless",
]

for t in tests:
    print(t)
    print(predict_intent(t))
    print("-" * 50)
