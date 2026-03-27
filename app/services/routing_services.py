def map_intent_to_department(intent):
    mapping = {
        "ACCOUNT_ISSUE": "Account Support Team",
        "PAYMENT_ISSUE": "Payments Team",
        "DELIVERY_ISSUE": "Logistics Team",
        "ORDER_ISSUE": "Orders Team",
        "SUPPORT_ISSUE": "General Support Team",
        "NO_ISSUE": "No Action Required",
    }
    return mapping.get(intent, "General Support Team")
