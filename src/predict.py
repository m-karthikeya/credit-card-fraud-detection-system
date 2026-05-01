#predict
def predict_transaction(model, scaler, transaction):
    """
    Predict a single transaction
    """
    transaction_scaled = scaler.transform([transaction])
    prediction = model.predict(transaction_scaled)[0]

    if prediction == 1:
        return "Fraud"
    else:
        return "Normal"