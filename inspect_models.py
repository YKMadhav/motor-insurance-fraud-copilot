from backend.model_loader import load_models

fraud, car = load_models()

print("\n========== FRAUD MODEL ==========")
print("Feature type:", type(fraud["features"]))
print("First 5 features:")
print(fraud["features"][:5])

print("\nEncoder type:", type(fraud["encoders"]))

try:
    print("Encoder keys:")
    print(fraud["encoders"].keys())
except Exception:
    print(fraud["encoders"])


print("\n========== CAR MODEL ==========")
print("Feature type:", type(car["features"]))
print("First 5 features:")
print(car["features"][:5])

print("\nEncoder type:", type(car["encoders"]))

try:
    print("Encoder keys:")
    print(car["encoders"].keys())
except Exception:
    print(car["encoders"])
